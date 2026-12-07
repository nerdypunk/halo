"""Wait until an HTTP server answers on `<url>/health`, saying every minute that it is still waiting; exit 1 after
30 minutes. The Hugging Face jobs run it before they talk to their vLLM server."""

import sys
import time
import urllib.request

ATTEMPTS, PAUSE_SECONDS = 180, 10


def main() -> int:
    url = sys.argv[1]
    for attempt in range(ATTEMPTS):
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5)
            return 0
        except OSError as error:
            if attempt % 6 == 0:
                sys.stdout.write(f"{url} is not up yet: {error}\n")
                sys.stdout.flush()
            time.sleep(PAUSE_SECONDS)
    sys.stdout.write(f"{url} never answered\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
