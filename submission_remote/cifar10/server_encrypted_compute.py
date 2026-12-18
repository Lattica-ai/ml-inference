"""Stage 7: run the batch's query on the remote worker."""
import json
import sys

import submission_utils

# lattica-query 2.27.0 sends a query as one request body within its 10 s connect timeout, which the 1.25 GB query of
# 1,000 images overruns over the internet. Its client takes no timeout from the caller, so stage 7 sets the worker
# transport's own: the send and the answer each get 10 minutes.
QUERY_TIMEOUT = (600.0, 600.0)   # seconds: (connect and send, read)

paths = submission_utils.init(sys.argv)

with submission_utils.get_lattica_client(paths) as client:
    client._worker._transport.request_timeout = QUERY_TIMEOUT
    result = client.query.execute(paths.QUERY_PATH.read_bytes())
    server_report = submission_utils.server_timing(client)
submission_utils.write_bytes(paths.RESULT_PATH, result)

paths.SERVER_REPORT_PATH.write_text(json.dumps({step: round(seconds, 4) for step, seconds in server_report.items()}))
