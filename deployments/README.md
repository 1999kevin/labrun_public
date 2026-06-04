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

For hosts that require Slurm for GPU access, set:

```toml
scheduler = "slurm"

[hosts.train.slurm]
partition = "normal"
gpus = 1
time = "02:00:00"
```

Then `labrun run train ...` submits the command with `gpu-sbatch` instead of
running it directly in the login shell.
