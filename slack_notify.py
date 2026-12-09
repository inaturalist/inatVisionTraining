"""
Slack notifications for long runs, posted only when SLACK_WEBHOOK_URL is set.
A failed post prints a warning and never stops the run.
"""

import json
import os
import socket
import time
import urllib.request
from contextlib import contextmanager


def post(text):
    url = os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        return
    data = json.dumps({"text": text}).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=15)
    except Exception as e:
        print(f"WARNING: could not post to Slack: {e}")


def elapsed(start):
    minutes = int(time.time() - start) // 60
    return f"{minutes // 60}h{minutes % 60:02d}m"


@contextmanager
def notify(what, config_file):
    """Posts when the block starts, and when it ends or fails. Lines appended
    to the yielded list are added to the success message."""
    host = socket.gethostname()
    start = time.time()
    details = []
    post(f":arrow_forward: *{what}* started on {host} (`{config_file}`)")
    try:
        yield details
    except BaseException as e:
        post(f":x: *{what}* failed on {host} after {elapsed(start)}: `{type(e).__name__}: {e}`")
        raise
    post("\n".join([f":white_check_mark: *{what}* done on {host} in {elapsed(start)}", *details]))
