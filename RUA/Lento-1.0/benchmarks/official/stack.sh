# Only the service started by this process may be stopped.
server=
service_dir=

check_stack_ports() {
    python -B - <<'PY'
import socket
for port in (8080, 26793, 28320, 29324):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1",port))
PY
}

start_stack() {
    service_dir="$1"
    local -a cmd=(runtime/engine/launcher.py)
    local server_path="$PYTHONPATH"
    if [[ $EXPECT_STACK == lento ]]; then
        server_path="$ROOT/runtime/RUAInfer"
        cmd=(-m ruainfer.cli.main serve --config "$LENTO_CONFIG"
             --log-dir "$service_dir/services" --state-dir "$service_dir/state" --timeout 900)
    fi
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4 PYTHONPATH="$server_path" WORK="$service_dir" \
        python -u -B "${cmd[@]}" >"$service_dir/server.log" 2>&1 9>&- &
    server=$!
    echo "$server" > "$service_dir/server.pid"
}

owns_stack() {
    [[ -n $server && -r /proc/$server/cmdline ]] &&
        [[ $(readlink "/proc/$server/fd/1") == "$service_dir/server.log" ]]
}

stop_stack() {
    if ! owns_stack; then return; fi
    # A service interrupted during startup may not own the HTTP port yet.
    if python -B - "$server" <<'PY'
import psutil, sys
owner = psutil.Process(int(sys.argv[1]))
raise SystemExit(0 if any(c.status=="LISTEN" and c.laddr.port==8080
                          for c in owner.net_connections("inet")) else 1)
PY
    then
        curl --noproxy '*' --max-time 120 -fsS -H 'Content-Type: application/json' -d '{}' \
            http://127.0.0.1:8080/v1/admin/shutdown >"$service_dir/shutdown.json" ||
            kill -TERM "$server" || true
    else
        kill -TERM "$server" || true
    fi
    for _ in {1..100}; do
        if ! owns_stack; then
            wait "$server" || true
            server=
            return
        fi
        sleep 2
    done
    echo "Server $server did not shut down" >&2
    return 4
}
