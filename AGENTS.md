# Private environment files

These instructions apply throughout this repository.

- Do not read, search inside, edit, copy, upload, or display `.env` or `.env.*` files in any directory, including through scripts, subprocesses, or symlinks.
- Exclude these files from content searches, bulk file reads, archives, and attachments. For ripgrep content searches, include `-g '!.env' -g '!.env.*'`.
- Do not source these files or run commands that expose their contents. Do not print environment variables or API keys.
- Use documented variable names and placeholders to explain configuration. Ask the user to configure credentials locally without sharing their values.
- Do not access a protected file unless the user explicitly authorizes that specific access in a later request.

This is agent guidance, not an operating-system access restriction.
