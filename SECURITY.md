# Security Policy

## Supported Versions

The latest commit on `main` is actively maintained.

| Version | Supported |
| --- | --- |
| `main` (latest) | Yes |
| Older commits | Best-effort |

## Reporting a Vulnerability

Please **do not** file public GitHub issues for undisclosed security vulnerabilities.

To report a vulnerability privately:

1. Open the repository on GitHub and click the **Security** tab.
2. Choose **Advisories** -> **Report a vulnerability** (GitHub Private Vulnerability Reporting).
3. Include affected scripts, reproduction steps, and impact details.

## Scope & Security Posture

- Pipeline scripts execute subprocess calls to `ffmpeg`, `ffprobe`, `blender`, and Playwright Chromium using argument lists (never shell string interpolation) and bind local preview servers strictly to `127.0.0.1`.
- Relevant vulnerability classes include command/argument injection via untrusted grid JSON files, path traversal in output asset generation, or unsafe deserialization.

Maintainers aim to acknowledge valid reports within 72 hours.
