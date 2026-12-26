package main

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"time"
)

func main() {
	addr := os.Getenv("LING_BIND")
	if addr == "" {
		addr = "127.0.0.1:18888"
	}
	u, _ := url.Parse("http://127.0.0.1:8899")
	p := httputil.NewSingleHostReverseProxy(u)
	p.FlushInterval = -1
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models", "/health", "/metrics":
			if r.Method != "GET" {
				http.Error(w, "GET only", 405)
				return
			}
		case "/v1/chat/completions", "/v1/completions", "/v1/responses":
			if r.Method != "POST" {
				http.Error(w, "POST only", 405)
				return
			}
			b, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 32<<20))
			var m map[string]json.RawMessage
			if err != nil || json.Unmarshal(b, &m) != nil {
				http.Error(w, "invalid request", 400)
				return
			}
			if string(m["model"]) == `"GLM-5.3-Flash-EXL3"` {
				m["model"] = json.RawMessage(`"Ling-3.3-flash"`)
				b, _ = json.Marshal(m)
			}
			r.Body = io.NopCloser(bytes.NewReader(b))
			r.ContentLength = int64(len(b))
			r.Header.Del("Content-Length")
		default:
			http.NotFound(w, r)
			return
		}
		r.Header.Del("Authorization")
		p.ServeHTTP(w, r)
	})
	log.Fatal((&http.Server{Addr: addr, Handler: h, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 90 * time.Second}).ListenAndServe())
}
