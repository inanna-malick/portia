set -euo pipefail

# Buck adds TPX metadata when it starts a configured external executor. Its
# bundled OSS runner takes the transport arguments and the test options.
while [[ ${1:-} == --buck-trace-id || ${1:-} == --config-entry ]]; do
    shift 2
done
transport=()
while [[ ${1:-} != -- ]]; do
    case ${1:-} in
        --executor-fd|--orchestrator-fd|--executor-addr|--orchestrator-addr)
            transport+=("$1" "$2")
            shift 2 ;;
        *) echo "Unexpected Buck test transport argument: ${1:-<missing>}" >&2; exit 2 ;;
    esac
done
shift
runner_name=$1
shift

# Keep a caller-specified executor timeout. Arguments after --test-arg belong
# to the test binary and must reach it unchanged, including any --timeout.
timeout=(--timeout 5400)
for argument in "$@"; do
    case $argument in
        --test-arg) break ;;
        --timeout|--timeout=*) timeout=(); break ;;
    esac
done
exec @buck2@ internal-test-runner "${transport[@]}" -- "$runner_name" "${timeout[@]}" "$@"
