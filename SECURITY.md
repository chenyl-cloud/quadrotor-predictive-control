# Security

Use [private vulnerability reporting](https://github.com/chenyl-cloud/quadrotor-predictive-control/security/advisories/new) for suspected vulnerabilities. Provide the affected version, minimal reproduction steps and expected impact. Keep credentials and personal data out of submissions. The current release is the supported version.

Use a clean environment and the versioned [asset registry](artifacts/manifest.json). Validate the archive and member digests before using weights. Only load trusted checkpoints with the restricted PyTorch loader. The NumPy examples use arrays with object deserialization disabled.

The software evaluates simulated systems. Real vehicles require separate validation of sensor interfaces, actuation, scheduling and failure handling.
