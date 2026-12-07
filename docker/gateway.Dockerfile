# arc-gateway — the Go OpenAI front door (see gateway/main.go).
FROM golang:1.22 AS build
WORKDIR /app
COPY gateway/go.mod ./
COPY gateway/main.go ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /arc-gateway .

FROM alpine:3.20
COPY --from=build /arc-gateway /usr/local/bin/arc-gateway
USER 65534:65534
EXPOSE 18080
ENTRYPOINT ["/usr/local/bin/arc-gateway"]
