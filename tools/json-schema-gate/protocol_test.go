package main

import (
	"encoding/hex"
	"encoding/json"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// TestToyServeProtocol builds the CPU-only C++ toy engine using the same
// json_schema_mask.hpp / EngineJson / J-command code as b70_engine and checks
// the J schema_hex -> F -> G protocol end to end in Go. No GPU involved.
func TestToyServeProtocol(t *testing.T) {
	src, err := filepath.Abs("../../b70-engine/tests/json_schema_mask_cpu_test.cpp")
	if err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(t.TempDir(), "json_schema_toy_serve")
	build := exec.Command("g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
		"-Wno-unknown-pragmas", "-pthread", src, "-o", bin)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("compile C++ toy serve: %v\n%s", err, out)
	}
	eng, err := startEngine(bin, []string{"--serve"}, 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer eng.close()
	if !eng.ready.jsonSchema {
		t.Fatalf("toy engine did not advertise json_schema=1: %s", eng.ready.raw)
	}

	run := func(schema any) (string, []int32) {
		t.Helper()
		raw, err := json.Marshal(schema)
		if err != nil {
			t.Fatal(err)
		}
		if err := eng.send("J schema_hex " + hex.EncodeToString(raw)); err != nil {
			t.Fatal(err)
		}
		if _, err := eng.expectPrefix("@@OK"); err != nil {
			t.Fatalf("J: %v", err)
		}
		if err := eng.send("F 1"); err != nil {
			t.Fatal(err)
		}
		if _, err := eng.expectPrefix("@@FED"); err != nil {
			t.Fatalf("F: %v", err)
		}
		if err := eng.send("G 128"); err != nil {
			t.Fatal(err)
		}
		var ids []int32
		var done doneInfo
		eos := false
		for {
			line, err := eng.readline(5 * time.Second)
			if err != nil {
				t.Fatalf("G read: %v", err)
			}
			if strings.HasPrefix(line, "@@TOK ") {
				id, err := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(line, "@@TOK")), 10, 32)
				if err != nil {
					t.Fatalf("bad TOK %q: %v", line, err)
				}
				ids = append(ids, int32(id))
			} else if strings.HasPrefix(line, "@@EOS ") {
				eos = true
			} else if strings.HasPrefix(line, "@@DONE ") {
				done = parseDone(line)
				break
			} else if strings.HasPrefix(line, "@@ERR ") {
				t.Fatalf("G error: %s", line)
			}
		}
		if !eos {
			t.Fatal("missing @@EOS")
		}
		if done.jsonComplete != 1 {
			t.Fatalf("json_complete=%d, want 1", done.jsonComplete)
		}
		var b strings.Builder
		for _, id := range ids {
			if id < 0 || id > 255 {
				t.Fatalf("toy token out of byte range: %d", id)
			}
			b.WriteByte(byte(id))
		}
		// Reset the toy sequence for the next request.
		if err := eng.send("R"); err != nil {
			t.Fatal(err)
		}
		if _, err := eng.expectPrefix("@@OK"); err != nil {
			t.Fatal(err)
		}
		if err := eng.send("J reset"); err != nil {
			t.Fatal(err)
		}
		if _, err := eng.expectPrefix("@@OK"); err != nil {
			t.Fatal(err)
		}
		return b.String(), ids
	}

	grepArgs := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []any{"pattern"},
		"properties": map[string]any{
			"pattern": map[string]any{"type": "string"},
			"path":    map[string]any{"type": "string"},
		},
	}
	text, _ := run(grepArgs)
	val, err := decodeJSONValue([]byte(text))
	if err != nil {
		t.Fatalf("direct output %q: %v", text, err)
	}
	if err := validateSchema(grepArgs, val); err != nil {
		t.Fatalf("direct output %q violates schema: %v", text, err)
	}

	envelope := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []any{"name", "arguments"},
		"properties": map[string]any{
			"name":      map[string]any{"const": "grep"},
			"arguments": grepArgs,
		},
	}
	text, _ = run(envelope)
	val, err = decodeJSONValue([]byte(text))
	if err != nil {
		t.Fatalf("envelope output %q: %v", text, err)
	}
	if err := validateSchema(envelope, val); err != nil {
		t.Fatalf("envelope output %q violates schema: %v", text, err)
	}
	obj := val.(map[string]any)
	if obj["name"] != "grep" {
		t.Fatalf("tool name = %v", obj["name"])
	}
	args, ok := obj["arguments"].(map[string]any)
	if !ok {
		t.Fatalf("arguments = %T", obj["arguments"])
	}
	if err := validateSchema(grepArgs, args); err != nil {
		t.Fatalf("arguments violate schema: %v", err)
	}

	// Invalid J schema is transactional and returns @@ERR bad_request J.
	if err := eng.send("J schema_hex 7b626164"); err != nil { // "{bad"
		t.Fatal(err)
	}
	line, err := eng.readline(5 * time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(line, "@@ERR bad_request J:") {
		t.Fatalf("bad J reply = %q", line)
	}
	if err := eng.send("Q"); err != nil {
		t.Fatal(err)
	}
	line, err = eng.readline(5 * time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(line, "@@BYE") {
		t.Fatalf("Q reply = %q", line)
	}
}
