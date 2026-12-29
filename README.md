# fastwc
fastwc — a fast wc rewrite

## Table of Contents
- [Quick Start](#quick-start)
- [Benchmarks](#benchmarks)
- [Uninstall](#uninstall)
- [Usage](#usage)
- [System Info](#system-info)

## Quick Start
- **On Arch**
```bash
paru -S fastwc
```
- **Non-arch**
```bash
cargo install fastwc
```
> **Note**: Make sure `~/.cargo/bin` is in your `PATH`. It's added automatically by rustup, but if `fastwc` isn't found, add this to your shell config file:
> ```bash
> # If you use Bash:
> export PATH="$HOME/.cargo/bin:$PATH"
>
> # If you use Fish:
> fish_add_path $HOME/.cargo/bin
>
> # If you use Zsh:
> export PATH="$PATH:$HOME/.cargo/bin"
> ```

```bash
fastwc /path/to/file
```

## Benchmarks

### 5GiB random

| Tool | Mean wall time | fastwc speedup |
|---|---:|---:|
| **fastwc 0.2.7** | **0.155s** | **—** |
| cw | 6.630s | 42.5× |
| GNU wc | 40.8s | 262× |
| uutils/wc | 46.308s | 297× |


## Uninstall
```bash
cargo uninstall fastwc
```

## Usage
`fastwc` does not add any additional flags to the original `wc`. All flags are the same and behave the same. The --help message was changed though.

## System Info

https://alphabet.is-a.dev/uses
