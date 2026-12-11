# Security boundaries

- Import only records you are authorized to hold. Keep databases, backups, reports and artifact files out of version control and the public website. Treat raw local lookup output as sensitive.
- The workbench does not contact indicators, download artifacts, execute supplied binaries or run tools proposed by a model. The behaviour benchmark executes only its bundled benign fixtures in temporary directories; it is not a malware sandbox. Do not connect a loopback model server to an external relay; Veyra does not control the daemon's egress.
- An analyst is responsible for checking evidence, preserving source licensing, assessing what can be shared, and validating rules in a separate defensive lab before deployment.
- Keep parsers and dependencies patched. Static inspection is not a sandbox or a guarantee of safety. Analyze hostile artifacts in an isolated environment.
- Limit filesystem permissions on the project workspace and apply local retention and encryption policies. Backups contain the original data and carry the same sensitivity.

Report a vulnerability privately using the repository's GitHub security reporting feature if enabled. Do not post real evidence, credentials, affected systems or samples to a public issue.
