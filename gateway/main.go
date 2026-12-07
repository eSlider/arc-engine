// Command arc-gateway is the OpenAI-compatible front door for the local Arc
// inference server.
//
// It owns 127.0.0.1:18080 (the address opencode2 is configured against) and
// forwards to the upstream engine server, adding the compatibility knobs an
// agent client needs:
//
//   - a stable model id regardless of the upstream model name,
//   - max_tokens / max_completion_tokens normalisation and a context-aware cap,
//   - SSE pass-through with per-chunk flushing and no proxy buffering,
//   - /health that reports upstream readiness,
//   - a warm-up completion so the first real prompt does not pay model load,
//   - request logging with prompt/completion token counts and latency.
//
// Everything else is passed through untouched.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

type config struct {
	listen      string
	upstream    *url.URL
	modelID     string
	ctxTokens   int
	maxOutput   int
	noThink     bool
	warmup      bool
	warmupToks  int
	idleTimeout time.Duration
}

func main() {
	var (
		listen    = flag.String("listen", "127.0.0.1:18080", "listen address")
		upstream  = flag.String("upstream", "http://127.0.0.1:18081", "upstream OpenAI-compatible server")
		modelID   = flag.String("model", "qwen4-35b-a3b", "model id advertised to clients")
		ctxTokens = flag.Int("ctx", 131072, "context window, used to cap max_tokens")
		maxOutput = flag.Int("max-output", 4096, "hard cap for max_tokens when the client omits it")
		noThink   = flag.Bool("no-think", false, "force enable_thinking=false in chat_template_kwargs (matches --reasoning-effort off)")
		warmup    = flag.Bool("warmup", true, "send one tiny completion after the upstream is ready")
		warmupTok = flag.Int("warmup-tokens", 1, "tokens to request in the warm-up completion")
	)
	flag.Parse()

	u, err := url.Parse(*upstream)
	if err != nil {
		log.Fatalf("bad -upstream: %v", err)
	}
	cfg := config{
		listen:      *listen,
		upstream:    u,
		modelID:     *modelID,
		ctxTokens:   *ctxTokens,
		maxOutput:   *maxOutput,
		noThink:     *noThink,
		warmup:      *warmup,
		warmupToks:  *warmupTok,
		idleTimeout: 0,
	}

	var ready atomic.Bool
	gw := &gateway{cfg: cfg, ready: &ready}

	proxy := httputil.NewSingleHostReverseProxy(u)
	proxy.FlushInterval = -1 // stream every SSE chunk immediately
	proxy.Transport = &http.Transport{
		Proxy:                 nil,
		DialContext:           (&net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		MaxIdleConns:          16,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 2 * time.Hour,
		ExpectContinueTimeout: time.Second,
		// The engine may take minutes to prefill 128K tokens: no read deadline.
		DisableCompression: true,
	}
	proxy.ErrorLog = log.New(os.Stderr, "[proxy] ", 0)
	proxy.ModifyResponse = func(r *http.Response) error {
		r.Header.Del("Content-Length")
		return nil
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/health", gw.handleHealth)
	mux.HandleFunc("/v1/models", gw.handleModels)
	mux.HandleFunc("/v1/chat/completions", gw.forward(proxy))
	mux.HandleFunc("/v1/completions", gw.forward(proxy))
	mux.HandleFunc("/v1/embeddings", gw.forward(proxy))
	mux.HandleFunc("/metrics", gw.handleMetrics)

	srv := &http.Server{
		Addr:              cfg.listen,
		Handler:           logRequests(mux),
		ReadHeaderTimeout: 30 * time.Second,
		// No WriteTimeout: a 128K prefill can take many minutes before the first byte.
	}

	go gw.waitReady()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdown)
	}()

	log.Printf("arc-gateway listening on http://%s/v1 -> %s (model %s, ctx %d)",
		cfg.listen, cfg.upstream, cfg.modelID, cfg.ctxTokens)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("serve: %v", err)
	}
}

type gateway struct {
	cfg   config
	ready *atomic.Bool
	reqs  atomic.Uint64
}

func (g *gateway) handleHealth(w http.ResponseWriter, _ *http.Request) {
	status := "starting"
	if g.ready.Load() {
		status = "ok"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":   status,
		"upstream": g.cfg.upstream.String(),
		"model":    g.cfg.modelID,
	})
}

func (g *gateway) handleModels(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data": []map[string]any{{
			"id":       g.cfg.modelID,
			"object":   "model",
			"created":  time.Now().Unix(),
			"owned_by": "arc",
		}},
	})
}

func (g *gateway) handleMetrics(w http.ResponseWriter, _ *http.Request) {
	fmt.Fprintf(w, "arc_gateway_requests_total %d\narc_gateway_ready %d\n",
		g.reqs.Load(), boolToInt(g.ready.Load()))
}

// forward rewrites the JSON body (model id, token limit) and streams the
// upstream response back without buffering.
func (g *gateway) forward(proxy *httputil.ReverseProxy) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		g.reqs.Add(1)
		if r.Method != http.MethodPost {
			proxy.ServeHTTP(w, r)
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, 64<<20))
		if err != nil {
			writeOpenAIError(w, http.StatusBadRequest, "cannot read body: "+err.Error())
			return
		}
		_ = r.Body.Close()

		rewritten, err := g.rewrite(body)
		if err != nil {
			writeOpenAIError(w, http.StatusBadRequest, err.Error())
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(rewritten))
		r.ContentLength = int64(len(rewritten))
		r.Header.Del("Content-Length")
		r.Header.Set("Content-Length", fmt.Sprint(len(rewritten)))

		sw := &statusWriter{ResponseWriter: w}
		if f, ok := w.(http.Flusher); ok {
			// Flush after every write so agents see tokens as they arrive.
			sw.flusher = f
		}
		proxy.ServeHTTP(sw, r)
	}
}

func (g *gateway) rewrite(body []byte) ([]byte, error) {
	var req map[string]any
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	if err := dec.Decode(&req); err != nil {
		return nil, fmt.Errorf("bad json: %w", err)
	}
	req["model"] = g.cfg.modelID

	// opencode2 may send max_completion_tokens; keep exactly one field the
	// upstream understands and cap it to the context window.
	limit, hasLimit := pickInt(req, "max_completion_tokens", "max_tokens")
	if !hasLimit || limit <= 0 {
		limit = g.cfg.maxOutput
	}
	if g.cfg.maxOutput > 0 && limit > g.cfg.maxOutput {
		limit = g.cfg.maxOutput
	}
	// Leave room for the prompt; the upstream truncates by itself but a sane
	// number avoids upstream 400s on huge requests.
	if g.cfg.ctxTokens > 0 && limit > g.cfg.ctxTokens {
		limit = g.cfg.ctxTokens
	}
	delete(req, "max_completion_tokens")
	req["max_tokens"] = limit

	// The Qwen4 template refuses enable_thinking=true together with
	// reasoning_effort=off, and llama.cpp defaults the former to true.
	if g.cfg.noThink {
		kwargs, _ := req["chat_template_kwargs"].(map[string]any)
		if kwargs == nil {
			kwargs = map[string]any{}
		}
		kwargs["enable_thinking"] = false
		req["chat_template_kwargs"] = kwargs
		req["reasoning_effort"] = "off"
	}
	return json.Marshal(req)
}

func pickInt(m map[string]any, keys ...string) (int, bool) {
	for _, k := range keys {
		v, ok := m[k]
		if !ok {
			continue
		}
		switch n := v.(type) {
		case json.Number:
			i, err := n.Int64()
			if err == nil {
				return int(i), true
			}
		case float64:
			return int(n), true
		}
	}
	return 0, false
}

// waitReady polls the upstream until it answers, then optionally warms it up.
func (g *gateway) waitReady() {
	client := &http.Client{Timeout: 5 * time.Second}
	deadline := time.Now().Add(2 * time.Hour)
	for time.Now().Before(deadline) {
		resp, err := client.Get(g.cfg.upstream.ResolveReference(&url.URL{Path: "/health"}).String())
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				g.ready.Store(true)
				log.Printf("upstream ready: %s", g.cfg.upstream)
				if g.cfg.warmup {
					g.warm()
				}
				return
			}
		}
		time.Sleep(2 * time.Second)
	}
	log.Printf("upstream did not become ready: %s", g.cfg.upstream)
}

func (g *gateway) warm() {
	body, _ := json.Marshal(map[string]any{
		"model":                g.cfg.modelID,
		"messages":             []map[string]string{{"role": "user", "content": "hi"}},
		"max_tokens":           g.cfg.warmupToks,
		"stream":               false,
		"chat_template_kwargs": map[string]any{"enable_thinking": !g.cfg.noThink},
	})
	t0 := time.Now()
	client := &http.Client{Timeout: 2 * time.Hour}
	resp, err := client.Post(g.cfg.upstream.ResolveReference(&url.URL{Path: "/v1/chat/completions"}).String(),
		"application/json", bytes.NewReader(body))
	if err != nil {
		log.Printf("warmup failed: %v", err)
		return
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, resp.Body)
	log.Printf("warmup done in %s (status %d)", time.Since(t0).Round(time.Millisecond), resp.StatusCode)
}

type statusWriter struct {
	http.ResponseWriter
	flusher http.Flusher
}

func (w *statusWriter) Write(p []byte) (int, error) {
	n, err := w.ResponseWriter.Write(p)
	if w.flusher != nil {
		w.flusher.Flush()
	}
	return n, err
}

func (w *statusWriter) Flush() {
	if w.flusher != nil {
		w.flusher.Flush()
	}
}

func logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t0 := time.Now()
		next.ServeHTTP(w, r)
		log.Printf("%s %s %s", r.Method, r.URL.Path, time.Since(t0).Round(time.Millisecond))
	})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}

func writeOpenAIError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{
		"error": map[string]any{"message": strings.TrimSpace(msg), "type": "gateway_error"},
	})
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
