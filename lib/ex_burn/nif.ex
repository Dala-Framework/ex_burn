defmodule ExBurn.Nif do
  @moduledoc """
  Rustler NIF stubs for interfacing with the Burn deep learning framework.

  This module is the stable Rustler binding surface. Higher-level code should
  prefer `ExBurn.Runtime` / `ExBurn.NifHelper` / `ExBurn.BurnBridge` so the
  runtime can be selected or substituted.

  ## Loading and packaging

  NIF loading is resolved at runtime by `ExBurn.Nif.Loader`.

  Precedence:
  - `EX_BURN_NIF_PATH` (or `config :ex_burn, :nif_path`) loads an app-bundled
    local library path.
  - `EX_BURN_TARGET` (or `config :ex_burn, :mobile_target`) overrides the
    resolved target triple used for precompiled artifact selection/diagnostics.
  - In dev/test (or when `EX_BURN_BUILD_FROM_SOURCE=1` / `config :ex_burn,
    :nif_mode, :build`) the local source build in `priv/native` is used.
  - In packaged mode, a matching precompiled artifact is required; checksum
    manifests (`checksum-Elixir.ExBurn.Nif.exs`) are verified before loading.

  Load failures are recorded for `ExBurn.Mobile.diagnostics/0` and surfaced as
  structured `ExBurn.Error` values when NIF functions are called.
  """

  alias ExBurn.Nif.Loader

  @on_load :__on_load__

  # Compile the native crate in dev/test/source-build workflows.
  # Skip compile when explicitly requested for precompiled-only packaging.
  otp_app = :ex_burn
  env = Application.compile_env(otp_app, __MODULE__, [])

  features =
    case System.get_env("RUSTLER_NIF_CARGO_FEATURES") || System.get_env("EX_BURN_CARGO_FEATURES") do
      nil -> nil
      "" -> nil
      value -> value |> String.split(",", trim: true) |> Enum.map(&String.trim/1)
    end

  compile_opts =
    [otp_app: otp_app, crate: :ex_burn_nif]
    |> then(fn opts -> if features, do: Keyword.put(opts, :features, features), else: opts end)

  skip_compile? =
    System.get_env("EX_BURN_SKIP_NIF_COMPILE") in ["1", "true"] or
      Keyword.get(env, :skip_compilation?) == true or
      Application.compile_env(otp_app, :nif_mode) == :precompiled

  unless skip_compile? do
    config = Rustler.Compiler.compile_crate(otp_app, env, compile_opts)

    for resource <- config.external_resources do
      @external_resource resource
    end
  end

  @compile {:no_warn_undefined, __MODULE__}

  @doc false
  def __on_load__ do
    case Loader.load_plan() do
      {:ok, path, meta} ->
        case :erlang.load_nif(String.to_charlist(path), 0) do
          :ok ->
            Loader.put_status(Map.merge(meta, %{loaded?: true, error: nil}))
            :ok

          {:error, {:reload, _}} ->
            Loader.put_status(Map.merge(meta, %{loaded?: true, error: nil}))
            :ok

          {:error, {reason, text}} ->
            message = "#{inspect(reason)}: #{to_charlist(text)}"
            Loader.put_status(Map.merge(meta, %{loaded?: false, error: message}))
            {:error, to_charlist(message)}
        end

      {:error, reason} ->
        {:error, to_charlist(Loader.load_error_message(nil, reason))}
    end
  end

  @doc false
  def __load_status__, do: Loader.status()

  # The Rust layer currently stores f32 data only. Reject other dtypes
  # *before* crossing the NIF boundary so users get a structured
  # ExBurn.Error instead of a Rust panic (or worse, silent byte
  # reinterpretation).
  defp validate_dtype!(:f32), do: :ok
  defp validate_dtype!("f32"), do: :ok

  defp validate_dtype!(other) do
    raise ExBurn.Error,
      op: :new_tensor,
      reason:
        "dtype #{inspect(other)} is not supported by the NIF yet — tensors are stored as :f32"
  end

  # ── Tensor Creation ──────────────────────────────────────────────

  def new_tensor(data, shape, type) do
    validate_dtype!(type)

    nif_call(:new_tensor, fn -> nif_new_tensor(data, shape, normalize_type(type)) end, %{
      shape: shape,
      type: type
    })
  end

  def empty_tensor(shape, type) do
    validate_dtype!(type)

    nif_call(:empty_tensor, fn -> nif_empty_tensor(shape, normalize_type(type)) end, %{
      shape: shape,
      type: type
    })
  end

  def zeros_tensor(shape, type) do
    validate_dtype!(type)

    nif_call(:zeros_tensor, fn -> nif_zeros_tensor(shape, normalize_type(type)) end, %{
      shape: shape,
      type: type
    })
  end

  def ones_tensor(shape, type) do
    validate_dtype!(type)

    nif_call(:ones_tensor, fn -> nif_ones_tensor(shape, normalize_type(type)) end, %{
      shape: shape,
      type: type
    })
  end

  defp normalize_type(type) when is_atom(type), do: Atom.to_string(type)
  defp normalize_type(type) when is_binary(type), do: type

  defp nif_call(op, fun, details) do
    fun.()
  rescue
    e in ExBurn.Error ->
      reraise %{e | op: e.op || op, details: e.details || details}, __STACKTRACE__

    e in ErlangError ->
      case e.original do
        :nif_not_loaded ->
          status = Loader.status()
          reason = status[:error] || status["error"] || "NIF is not loaded"

          reraise ExBurn.Error,
                  [
                    op: op,
                    reason: reason,
                    details:
                      Map.merge(details, %{
                        target: status[:target] || status["target"],
                        nif_source: status[:source] || status["source"],
                        nif_path: status[:path] || status["path"]
                      })
                  ],
                  __STACKTRACE__

        _ ->
          reraise ExBurn.Error,
                  [op: op, reason: Exception.message(e), details: details],
                  __STACKTRACE__
      end

    e ->
      reraise ExBurn.Error,
              [op: op, reason: Exception.message(e), details: details],
              __STACKTRACE__
  end

  # ── Tensor Inspection ────────────────────────────────────────────

  def tensor_shape(tensor), do: nif_tensor_shape(tensor)
  def tensor_dtype(tensor), do: nif_tensor_dtype(tensor)
  def tensor_to_binary(tensor), do: nif_tensor_to_binary(tensor)
  def tensor_numel(tensor), do: nif_tensor_numel(tensor)

  # ── Element-wise Arithmetic ──────────────────────────────────────

  def add_tensor(a, b), do: nif_add_tensor(a, b)
  def sub_tensor(a, b), do: nif_sub_tensor(a, b)
  def mul_tensor(a, b), do: nif_mul_tensor(a, b)
  def div_tensor(a, b), do: nif_div_tensor(a, b)
  def neg_tensor(a), do: nif_neg_tensor(a)
  def abs_tensor(a), do: nif_abs_tensor(a)
  def exp_tensor(a), do: nif_exp_tensor(a)
  def log_tensor(a), do: nif_log_tensor(a)
  def sqrt_tensor(a), do: nif_sqrt_tensor(a)
  def pow_tensor(a, exp), do: nif_pow_tensor(a, exp)
  def sigmoid_tensor(a), do: nif_sigmoid_tensor(a)
  def tanh_tensor(a), do: nif_tanh_tensor(a)
  def relu_tensor(a), do: nif_relu_tensor(a)

  # ── Reductions ───────────────────────────────────────────────────

  def sum_tensor(a), do: nif_sum_tensor(a)
  def mean_tensor(a), do: nif_mean_tensor(a)
  def max_tensor(a), do: nif_max_tensor(a)
  def min_tensor(a), do: nif_min_tensor(a)

  # ── Linear Algebra ───────────────────────────────────────────────

  def matmul_tensor(a, b), do: nif_matmul_tensor(a, b)
  def transpose_tensor(a), do: nif_transpose_tensor(a)
  def dot_tensor(a, b), do: nif_dot_tensor(a, b)

  # ── Shape Manipulation ───────────────────────────────────────────

  def reshape_tensor(a, shape), do: nif_reshape_tensor(a, shape)
  def broadcast_tensor(a, shape), do: nif_broadcast_tensor(a, shape)
  def concat_tensor(a, b), do: nif_concat_tensor(a, b)

  # ── Autograd / Backward ──────────────────────────────────────────

  def backward_tensor(a), do: nif_backward_tensor(a)
  def grad_tensor(tensor, var), do: nif_grad_tensor(tensor, var)

  # ── Device Management ────────────────────────────────────────────

  def gpu_available, do: nif_gpu_available()
  def device_name, do: nif_device_name()
  def to_gpu(tensor), do: nif_to_gpu(tensor)
  def to_cpu(tensor), do: nif_to_cpu(tensor)

  # ── Memory Management ────────────────────────────────────────────

  def free_tensor(tensor), do: nif_free_tensor(tensor)

  # ── Tensor Creation (cont.) ──────────────────────────────────────

  def eye_tensor(size, type) do
    validate_dtype!(type)
    nif_eye_tensor(size, normalize_type(type))
  end

  def iota_tensor(shape, axis, type) do
    validate_dtype!(type)
    nif_iota_tensor(shape, axis, normalize_type(type))
  end

  # ── Neural Network Operations ────────────────────────────────────

  def softmax_tensor(a, dim), do: nif_softmax_tensor(a, dim)
  def layer_norm_tensor(a, dim, eps), do: nif_layer_norm_tensor(a, dim, eps)

  # ── Loss Functions ──────────────────────────────────────────────

  def cross_entropy_loss(pred, target), do: nif_cross_entropy_loss(pred, target)
  def mse_loss(pred, target), do: nif_mse_loss(pred, target)

  # ── Regularization ──────────────────────────────────────────────

  def dropout(tensor, prob), do: nif_dropout(tensor, prob)

  # ── Extended Ops (Burn 0.22.x) ──────────────────────────────────

  def hypot_tensor(a, b), do: nif_hypot_tensor(a, b)
  def silu_tensor(a), do: nif_silu_tensor(a)
  def swish_tensor(a), do: silu_tensor(a)
  def mish_tensor(a), do: nif_mish_tensor(a)
  def log_sigmoid_tensor(a), do: nif_log_sigmoid_tensor(a)

  def hard_tanh_tensor(a, min_val \\ -1.0, max_val \\ 1.0),
    do: nif_hard_tanh_tensor(a, min_val, max_val)

  def threshold_tensor(a, threshold, value), do: nif_threshold_tensor(a, threshold, value)

  def rrelu_tensor(a, lower \\ 0.125, upper \\ 1.0 / 3.0, training \\ false),
    do: nif_rrelu_tensor(a, lower, upper, training)

  def cosine_similarity(a, b, dim \\ -1, eps \\ 1.0e-8), do: nif_cosine_similarity(a, b, dim, eps)

  def pairwise_distance(a, b, p \\ 2.0, eps \\ 1.0e-6, keepdim \\ false),
    do: nif_pairwise_distance(a, b, p, eps, keepdim)

  def triplet_margin_loss(anchor, positive, negative, margin \\ 1.0, p \\ 2.0, eps \\ 1.0e-6),
    do: nif_triplet_margin_loss(anchor, positive, negative, margin, p, eps)

  # ── Raw NIF entry points (registered in Rust) ────────────────────

  @doc """
  Returns the number of NIF functions registered by the Rust library.
  """
  def debug_nif_count, do: :erlang.nif_error(:nif_not_loaded)

  def nif_new_tensor(_data, _shape, _type), do: :erlang.nif_error(:nif_not_loaded)
  def nif_empty_tensor(_shape, _type), do: :erlang.nif_error(:nif_not_loaded)
  def nif_zeros_tensor(_shape, _type), do: :erlang.nif_error(:nif_not_loaded)
  def nif_ones_tensor(_shape, _type), do: :erlang.nif_error(:nif_not_loaded)
  def nif_tensor_shape(_tensor), do: :erlang.nif_error(:nif_not_loaded)
  def nif_tensor_dtype(_tensor), do: :erlang.nif_error(:nif_not_loaded)
  def nif_tensor_to_binary(_tensor), do: :erlang.nif_error(:nif_not_loaded)
  def nif_tensor_numel(_tensor), do: :erlang.nif_error(:nif_not_loaded)
  def nif_add_tensor(_a, _b), do: :erlang.nif_error(:nif_not_loaded)
  def nif_sub_tensor(_a, _b), do: :erlang.nif_error(:nif_not_loaded)
  def nif_mul_tensor(_a, _b), do: :erlang.nif_error(:nif_not_loaded)
  def nif_div_tensor(_a, _b), do: :erlang.nif_error(:nif_not_loaded)
  def nif_neg_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_abs_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_exp_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_log_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_sqrt_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_pow_tensor(_a, _exp), do: :erlang.nif_error(:nif_not_loaded)
  def nif_sigmoid_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_tanh_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_relu_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_sum_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_mean_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_max_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_min_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_matmul_tensor(_a, _b), do: :erlang.nif_error(:nif_not_loaded)
  def nif_transpose_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_dot_tensor(_a, _b), do: :erlang.nif_error(:nif_not_loaded)
  def nif_reshape_tensor(_a, _shape), do: :erlang.nif_error(:nif_not_loaded)
  def nif_broadcast_tensor(_a, _shape), do: :erlang.nif_error(:nif_not_loaded)
  def nif_concat_tensor(_a, _b), do: :erlang.nif_error(:nif_not_loaded)
  def nif_backward_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_grad_tensor(_tensor, _var), do: :erlang.nif_error(:nif_not_loaded)
  def nif_gpu_available, do: :erlang.nif_error(:nif_not_loaded)
  def nif_device_name, do: :erlang.nif_error(:nif_not_loaded)
  def nif_to_gpu(_tensor), do: :erlang.nif_error(:nif_not_loaded)
  def nif_to_cpu(_tensor), do: :erlang.nif_error(:nif_not_loaded)
  def nif_free_tensor(_tensor), do: :erlang.nif_error(:nif_not_loaded)
  def nif_eye_tensor(_size, _type), do: :erlang.nif_error(:nif_not_loaded)
  def nif_iota_tensor(_shape, _axis, _type), do: :erlang.nif_error(:nif_not_loaded)
  def nif_softmax_tensor(_a, _dim), do: :erlang.nif_error(:nif_not_loaded)
  def nif_layer_norm_tensor(_a, _dim, _eps), do: :erlang.nif_error(:nif_not_loaded)
  def nif_cross_entropy_loss(_pred, _target), do: :erlang.nif_error(:nif_not_loaded)
  def nif_mse_loss(_pred, _target), do: :erlang.nif_error(:nif_not_loaded)
  def nif_dropout(_tensor, _prob), do: :erlang.nif_error(:nif_not_loaded)
  def nif_hypot_tensor(_a, _b), do: :erlang.nif_error(:nif_not_loaded)
  def nif_silu_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_mish_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_log_sigmoid_tensor(_a), do: :erlang.nif_error(:nif_not_loaded)
  def nif_hard_tanh_tensor(_a, _min_val, _max_val), do: :erlang.nif_error(:nif_not_loaded)
  def nif_threshold_tensor(_a, _threshold, _value), do: :erlang.nif_error(:nif_not_loaded)
  def nif_rrelu_tensor(_a, _lower, _upper, _training), do: :erlang.nif_error(:nif_not_loaded)
  def nif_cosine_similarity(_a, _b, _dim, _eps), do: :erlang.nif_error(:nif_not_loaded)
  def nif_pairwise_distance(_a, _b, _p, _eps, _keepdim), do: :erlang.nif_error(:nif_not_loaded)

  def nif_triplet_margin_loss(_anchor, _positive, _negative, _margin, _p, _eps),
    do: :erlang.nif_error(:nif_not_loaded)
end
