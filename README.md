# jupyter_ai_jupyternaut

[![Github Actions Status](https://github.com/jupyter-ai-contrib/jupyter-ai-jupyternaut/workflows/Build/badge.svg)](https://github.com/jupyter-ai-contrib/jupyter-ai-jupyternaut/actions/workflows/build.yml)

Package providing Jupyternaut, a custom AI persona in Jupyter AI.

This extension is composed of a Python package named `jupyter_ai_jupyternaut`
for the server extension and a NPM package named `@jupyter-ai/jupyternaut`
for the frontend extension.

## QUICK START

Everything that follows after this section was from the extension template. We
will need to revise the rest of this README.

Development install:

```
micromamba install uv jupyterlab nodejs=22
jlpm
jlpm dev:install
```

## Requirements

- JupyterLab >= 4.0.0

## Install

To install the extension, execute:

```bash
pip install jupyter_ai_jupyternaut
```

## Optional features

The core package provides Jupyternaut's chat and notebook tools, keeping
conversation memory in memory. Persistent conversation memory is available as an
optional extra:

| Extra         | Enables                                                                                                                     | Without it                                                              |
| ------------- | --------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `persistence` | Conversation memory persisted to a local SQLite database so it survives server restarts (via `langgraph-checkpoint-sqlite`) | Conversation memory is kept only for the lifetime of the server process |
| `all`         | All optional runtime features. Currently this is the same as `persistence`                                                  | —                                                                       |

For example:

```bash
# persistent conversation memory
pip install "jupyter_ai_jupyternaut[persistence]"
# every optional feature
pip install "jupyter_ai_jupyternaut[all]"
```

## Uninstall

To remove the extension, execute:

```bash
pip uninstall jupyter_ai_jupyternaut
```

## Troubleshoot

If you are seeing the frontend extension, but it is not working, check
that the server extension is enabled:

```bash
jupyter server extension list
```

If the server extension is installed and enabled, but you are not seeing
the frontend extension, check the frontend extension is installed:

```bash
jupyter labextension list
```

## Contributing

If you would like to contribute to this extension, please refer to the [Contributing Guide](CONTRIBUTING.md).
