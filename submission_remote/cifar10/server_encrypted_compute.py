"""Stage 7: run the batch's query on the remote worker."""
import json
import sys

import submission_utils

paths = submission_utils.init(sys.argv)

with submission_utils.get_lattica_client(paths) as client:
    result = client.query.execute(paths.QUERY_PATH.read_bytes())
    server_report = submission_utils.server_timing(client)
submission_utils.write_bytes(paths.RESULT_PATH, result)

paths.SERVER_REPORT_PATH.write_text(json.dumps({step: round(seconds, 4) for step, seconds in server_report.items()}))
