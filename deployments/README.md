# Deployment Examples

This directory contains public-safe templates only.

- `servers.example.toml`: shared server definitions with placeholder values.
- `labrun.example.toml`: a project deployment file that references the example
  server.

For private use, copy these files to names without `.example` and edit them:

```bash
cp deployments/servers.example.toml deployments/servers.toml
cp deployments/labrun.example.toml deployments/my-project.toml
```

Do not commit real private server addresses, usernames, ports, passwords, or
machine-specific local paths.
