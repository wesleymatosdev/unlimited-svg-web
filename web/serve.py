"""Static server for the ORT-Web bench. Correct MIME types for .mjs/.wasm/.onnx/.data
(stock http.server serves .mjs as octet-stream, which Chrome rejects for ES modules).
Threaded so a multi-GB model fetch does not block other requests.

Usage: python3 serve.py [port]   (default 8765, binds 127.0.0.1 only)
"""
import http.server
import os
import socketserver
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
ROOT = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
        ".data": "application/octet-stream",
        ".json": "application/json",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        # large model files: let the browser cache them across reloads
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):  # keep the log quiet; errors still print
        if args and str(args[1]).startswith(("4", "5")):
            sys.stderr.write("HTTP %s %s\n" % (args[1], self.path))


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    with Server(("127.0.0.1", PORT), Handler) as httpd:
        print(f"serving {ROOT} on http://127.0.0.1:{PORT}", flush=True)
        httpd.serve_forever()
