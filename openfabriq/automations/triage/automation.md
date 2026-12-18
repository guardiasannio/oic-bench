---
when:
  issue.labeled: { labels: [triage-oic-bench] }
from: maintainers
agent: triage
can:
  - create_pull_request
  - add_comment
  - remove_labels: [triage-oic-bench]
---
A maintainer labelled this issue `triage-oic-bench`. Reproduce the issue, fix it at the root, prove
it with a test and open a pull request.

If the issue cannot be reproduced, say so in a comment, remove `triage-oic-bench`, and stop.
