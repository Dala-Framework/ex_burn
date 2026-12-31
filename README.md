# ExBurn

[![CI](https://github.com/ohhi-vn/ex_burn/actions/workflows/ci.yml/badge.svg)](https://github.com/ohhi-vn/ex_burn/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Hex.pm](https://img.shields.io/hexpm/v/ex_burn.svg)](https://hex.pm/packages/ex_burn)
[![Documentation](https://img.shields.io/badge/hexdocs-docs-purple.svg)](https://hexdocs.pm/ex_burn)

> **Early alpha (v0.7.x).** API may change; not recommended for production.

ExBurn connects [Nx](https://github.com/elixir-nx/nx)/[Axon](https://github.com/elixir-nx/axon) to [Burn](https://github.com/tracel-ai/burn) (Rust) through a Rustler NIF, aiming to run ML workloads on CPU and GPU backends (CUDA/Metal/Vulkan via CubeCL).

## Install

```elixir
def deps do
  [
    {:ex_burn, "~> 0.7"},
    {:nx, "~> 1.1"},
    {:axon, "~> 0.8"} # optional, for model/training APIs
  ]
end
```

```bash
mix deps.get
mix compile   # compiles the Rust NIF (first build can take a few minutes)
```

Prereqs: Elixir ~> 1.18 / OTP 27+, Rust stable toolchain. The NIF builds CPU-only by default; see [GPU build](#gpu-build).

## Quick Start

```elixir
# Verify NIF + Nx backend pipeline
ExBurn.smoke_test() #=> :ok
ExBurn.summary()

# Use ExBurn as an Nx backend
Nx.default_backend(ExBurn.Backend)
Nx.tensor([1.0, 2.0, 3.0]) |> Nx.add(Nx.tensor([4.0, 5.0, 6.0])) |> Nx.to_list()
#=> [5.0, 7.0, 9.0]
```

### Defn (GPU-compiled expressions)

```elixir
Nx.default_backend(ExBurn.Backend)
Nx.Defn.global_default_options(compiler: ExBurn.Defn.Compiler)

defmodule MyMath do
  import Nx.Defn
  defn add_and_scale(x, y, scale), do: x |> Nx.add(y) |> Nx.multiply(scale)
end

MyMath.add_and_scale(Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0]), Nx.tensor(2.0))
```

### Axon training (basic)

```elixir
model =
  Axon.input("input", shape: {nil, 784})
  |> Axon.dense(256, activation: :relu)
  |> Axon.dense(10)

compiled = ExBurn.Model.compile(model, loss: :cross_entropy, optimizer: :adam, learning_rate: 0.001)
trained = ExBurn.Training.fit(compiled, {train_x, train_y}, epochs: 10, batch_size: 32)
{:ok, output} = ExBurn.Model.forward(trained, input_tensor)
```

### Serving

```elixir
serving = ExBurn.Serving.new(trained, batch_size: 8, batch_timeout: 10)
%{output: output} = Nx.Serving.run(serving, Nx.Batch.stack([input1, input2]))
```

## What Works (Alpha)

- `Nx.Backend` + `Nx.Defn.Compiler` integration (basic/shape/reduction/linalg paths where implemented)
- Rust NIF bridge to Burn/CubeCL
- Axon model compile/forward/training loop (Adam/SGD/RMSprop), callbacks, save/load, freeze/unfreeze
- Nx.Serving integration and Nx backend interop (`backend_transfer/copy`, `to_batched`)
- CUDA/Metal/Vulkan backends when built with the matching feature

Planned/partial: full dtype preservation, autodiff gradients (current default is numerical), broader Nx.LinAlg coverage, precompiled NIF binaries.

## Limitations

- **f32 storage:** NIF stores tensors as `f32`. Non-f32 values are converted at the Nx backend boundary; direct tensor APIs may raise for unsupported dtypes.
- **Mobile (iOS/Android arm64):** runtime detection/diagnostics via `ExBurn.Mobile`, mobile cross-compilation build paths, and precompiled/app-bundled NIF loading support.
- **Gradients:** training uses numerical gradients (`:numerical` / `:numerical_batch`), not Burn autodiff yet.
- **Global backend mutation:** `Training.fit/3` does not change the global Nx backend by default (`set_default_backend?: true` to opt in).
- **Direct NIF calls:** `ExBurn.BurnBridge`/`ExBurn.Nif` have stricter shape/rank constraints than the Nx backend (e.g. 2-D matmul/transpose fast path, scalar pow exponent). Prefer Nx backend unless you need raw NIF ops.

## GPU Build

```bash
./build.sh              # auto-detect: cuda / metal / vulkan / cpu
./build.sh metal        # force backend
# or: RUSTLER_NIF_CARGO_FEATURES=cuda mix compile
```

Runtime checks:

```elixir
ExBurn.device_name()
ExBurn.device_info()
ExBurn.cuda_available?()
ExBurn.runtime_info()
ExBurn.select_runtime(:cpu)
```

## Docs / Examples

- Guides: `guides/` (getting started, training, mobile, architecture, optimization)
- Examples: `examples/*.exs` (e.g. `mix run examples/linear_regression.exs`)
- Benchmarks: `bench/*.exs`
- Tests: `mix test` (GPU-tagged tests excluded when unavailable)

## Development

```bash
mix test
mix test --cover
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for workflow and adding ops.

## License

Apache 2.0
