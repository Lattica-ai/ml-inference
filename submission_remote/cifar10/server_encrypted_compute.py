"""Stage 7: run the queries on the remote worker, one after another."""
import json
import sys
from collections import Counter

import submission_utils

paths = submission_utils.init(sys.argv)

# The server's timing of each step, summed over the queries
server_report = Counter()
with submission_utils.get_lattica_client() as client:
    for image in range(paths.NUM_IMAGES):
        ct_res = client.query.execute(paths.ct_upload_path(image).read_bytes())
        server_report.update(submission_utils.server_timing(client))
        submission_utils.write_bytes(paths.ct_download_path(image), ct_res)

paths.SERVER_REPORT_PATH.write_text(json.dumps({step: round(seconds, 4) for step, seconds in server_report.items()}))
