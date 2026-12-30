defmodule ExBurn.BurnBridge do
  @moduledoc """
  High-level bridge for Burn operations.

  ⚠️ **EXPERIMENTAL**: The GPU (ExCubecl) integration in this module
  is a placeholder for future functionality. The `to_gpu` path and
  related GPU buffer operations are not yet fully integrated.

  This module provides a direct API to Burn tensor operations, bypassing
  the Nx abstraction layer for cases where you need more control or want
  to avoid the overhead of Nx ↔ Burn conversions.

  ## Usage

      # Create tensors directly
      t1 = ExBurn.BurnBridge.zeros([3, 3], :f32)
      t2 = ExBurn.BurnBridge.ones([3, 3], :f32)

      # Perform operations
      t3 = ExBurn.BurnBridge.add(t1, t2)

      # Convert to Nx when needed
      {:ok, nx_tensor} = ExBurn.BurnBridge.to_nx(t3)
  """

  alias ExBurn.Tensor, as: BT
  alias ExBurn.Error
  alias ExBurn.Runtime

  # ExCubecl is an optional dependency — suppress undefined-module warnings
  # and guard calls when it is not available.
  @compile {:no_warn_undefined, ExCubecl}
  defp cubecl_loaded?, do: Code.ensure_loaded?(ExCubecl)

  defp ensure_cubecl!(op) do
    if cubecl_loaded?() do
      :ok
    else
      raise Error, op: op, reason: "ExCubecl is not available"
    end
  end

  defp runtime!(op, args), do: Runtime.execute!(op, args)

  # ── Tensor Creation ──────────────────────────────────────────────

  @doc "Creates a tensor filled with zeros."
  @spec zeros([non_neg_integer()], BT.burn_type()) :: BT.t()
  def zeros(shape, type \\ :f32) do
    ref = runtime!(:zeros_tensor, [shape, Atom.to_string(type)])
    %BT{ref: ref, shape: shape, type: type}
  end

  @doc "Creates a tensor filled with ones."
  @spec ones([non_neg_integer()], BT.burn_type()) :: BT.t()
  def ones(shape, type \\ :f32) do
    ref = runtime!(:ones_tensor, [shape, Atom.to_string(type)])
    %BT{ref: ref, shape: shape, type: type}
  end

  @doc "Creates a tensor from an Nx tensor."
  @spec from_nx(Nx.Tensor.t()) :: BT.t()
  def from_nx(%Nx.Tensor{} = tensor) do
    case BT.from_nx(tensor) do
      {:ok, bt} -> bt
      {:error, reason} -> raise Error, op: :from_nx, reason: reason
    end
  end

  @doc "Converts a Burn tensor to Nx."
  @spec to_nx(BT.t()) :: Nx.Tensor.t()
  def to_nx(%BT{} = bt) do
    case BT.to_nx(bt) do
      {:ok, tensor} -> tensor
      {:error, reason} -> raise Error, op: :to_nx, reason: reason
    end
  end

  @doc "Creates a random tensor with uniform distribution."
  @spec rand([non_neg_integer()], BT.burn_type(), float(), float()) :: BT.t()
  def rand(shape, type \\ :f32, low \\ 0.0, high \\ 1.0) do
    # Use Nx to generate random values, then convert to Burn tensor
    nx_type = burn_type_to_nx_type(type)
    key = Nx.Random.key(System.os_time())
    {nx_tensor, _} = Nx.Random.uniform(key, low, high, shape: List.to_tuple(shape), type: nx_type)
    data = Nx.to_binary(nx_tensor)
    ref = runtime!(:new_tensor, [data, shape, Atom.to_string(type)])
    %BT{ref: ref, shape: shape, type: type}
  end

  defp burn_type_to_nx_type(:f32), do: {:f, 32}
  defp burn_type_to_nx_type(:f64), do: {:f, 64}
  defp burn_type_to_nx_type(:i32), do: {:s, 32}
  defp burn_type_to_nx_type(:i64), do: {:s, 64}
  defp burn_type_to_nx_type(_), do: {:f, 32}

  @doc "Creates a GPU buffer via ExCubecl from a list of values."
  @spec buffer(list(), [non_neg_integer()], atom()) :: ExCubecl.buffer_ref()
  def buffer(data, shape, type \\ :f32) do
    ensure_cubecl!(:buffer)

    case ExCubecl.buffer(data, shape, type) do
      {:ok, buf} -> buf
      {:error, reason} -> raise Error, op: :buffer, reason: inspect(reason)
    end
  end

  @doc "Creates a GPU buffer via ExCubecl, raising on error."
  def buffer!(data, shape, type \\ :f32) do
    ensure_cubecl!(:buffer!)
    ExCubecl.buffer!(data, shape, type)
  end

  @doc "Reads data from an ExCubecl buffer."
  @spec read_buffer(ExCubecl.buffer_ref()) :: binary()
  def read_buffer(buf) do
    ensure_cubecl!(:read_buffer)

    case ExCubecl.read(buf) do
      {:ok, data} -> data
      {:error, reason} -> raise Error, op: :read_buffer, reason: inspect(reason)
    end
  end

  @doc "Returns the shape of an ExCubecl buffer."
  @spec buffer_shape(ExCubecl.buffer_ref()) :: [non_neg_integer()]
  def buffer_shape(buf) do
    ensure_cubecl!(:buffer_shape)

    case ExCubecl.shape(buf) do
      {:ok, shape} -> shape
      {:error, reason} -> raise Error, op: :buffer_shape, reason: inspect(reason)
    end
  end

  @doc "Returns the byte size of an ExCubecl buffer."
  @spec buffer_size(ExCubecl.buffer_ref()) :: non_neg_integer()
  def buffer_size(buf) do
    ensure_cubecl!(:buffer_size)

    case ExCubecl.size(buf) do
      {:ok, size} -> size
      {:error, reason} -> raise Error, op: :buffer_size, reason: inspect(reason)
    end
  end

  # ── Arithmetic ───────────────────────────────────────────────────

  @spec add(BT.t(), BT.t()) :: BT.t()
  def add(%BT{ref: ref_a, shape: shape, type: type}, %BT{ref: ref_b}) do
    ref = runtime!(:add_tensor, [ref_a, ref_b])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec sub(BT.t(), BT.t()) :: BT.t()
  def sub(%BT{ref: ref_a, shape: shape, type: type}, %BT{ref: ref_b}) do
    ref = runtime!(:sub_tensor, [ref_a, ref_b])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec mul(BT.t(), BT.t()) :: BT.t()
  def mul(%BT{ref: ref_a, shape: shape, type: type}, %BT{ref: ref_b}) do
    ref = runtime!(:mul_tensor, [ref_a, ref_b])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec div(BT.t(), BT.t()) :: BT.t()
  def div(%BT{ref: ref_a, shape: shape, type: type}, %BT{ref: ref_b}) do
    ref = runtime!(:div_tensor, [ref_a, ref_b])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec neg(BT.t()) :: BT.t()
  def neg(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:neg_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec abs(BT.t()) :: BT.t()
  def abs(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:abs_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec exp(BT.t()) :: BT.t()
  def exp(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:exp_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec log(BT.t()) :: BT.t()
  def log(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:log_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec sqrt(BT.t()) :: BT.t()
  def sqrt(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:sqrt_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec sigmoid(BT.t()) :: BT.t()
  def sigmoid(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:sigmoid_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec relu(BT.t()) :: BT.t()
  def relu(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:relu_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec silu(BT.t()) :: BT.t()
  def silu(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:silu_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec swish(BT.t()) :: BT.t()
  def swish(tensor), do: silu(tensor)

  @spec mish(BT.t()) :: BT.t()
  def mish(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:mish_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec log_sigmoid(BT.t()) :: BT.t()
  def log_sigmoid(%BT{ref: ref, shape: shape, type: type}) do
    ref = runtime!(:log_sigmoid_tensor, [ref])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec hard_tanh(BT.t(), number(), number()) :: BT.t()
  def hard_tanh(%BT{ref: ref, shape: shape, type: type}, min_val \\ -1.0, max_val \\ 1.0) do
    ref = runtime!(:hard_tanh_tensor, [ref, min_val * 1.0, max_val * 1.0])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec threshold(BT.t(), number(), number()) :: BT.t()
  def threshold(%BT{ref: ref, shape: shape, type: type}, threshold, value) do
    ref = runtime!(:threshold_tensor, [ref, threshold * 1.0, value * 1.0])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec rrelu(BT.t(), number(), number(), boolean()) :: BT.t()
  def rrelu(
        %BT{ref: ref, shape: shape, type: type},
        lower \\ 0.125,
        upper \\ 1.0 / 3.0,
        training \\ false
      ) do
    ref = runtime!(:rrelu_tensor, [ref, lower * 1.0, upper * 1.0, training])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec hypot(BT.t(), BT.t()) :: BT.t()
  def hypot(%BT{ref: ref_a, shape: shape, type: type}, %BT{ref: ref_b}) do
    ref = runtime!(:hypot_tensor, [ref_a, ref_b])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec cosine_similarity(BT.t(), BT.t(), integer(), float()) :: BT.t()
  def cosine_similarity(
        %BT{ref: a, shape: shape, type: type},
        %BT{ref: b},
        dim \\ -1,
        eps \\ 1.0e-8
      ) do
    ref = runtime!(:cosine_similarity, [a, b, dim, eps])

    out_shape =
      case shape do
        [_] -> [1]
        [r, _c] when dim in [1, -1] -> [r, 1]
        [_, c] when dim == 0 -> [1, c]
        _ -> shape
      end

    %BT{ref: ref, shape: out_shape, type: type}
  end

  @spec pairwise_distance(BT.t(), BT.t(), float(), float(), boolean()) :: BT.t()
  def pairwise_distance(
        %BT{ref: a, shape: shape, type: type},
        %BT{ref: b},
        p \\ 2.0,
        eps \\ 1.0e-6,
        keepdim \\ false
      ) do
    ref = runtime!(:pairwise_distance, [a, b, p, eps, keepdim])
    out_shape = if keepdim, do: shape, else: [hd(shape)]
    %BT{ref: ref, shape: out_shape, type: type}
  end

  @spec triplet_margin_loss(BT.t(), BT.t(), BT.t(), float(), float(), float()) :: BT.t()
  def triplet_margin_loss(
        %BT{ref: a, type: type},
        %BT{ref: p},
        %BT{ref: n},
        margin \\ 1.0,
        pnorm \\ 2.0,
        eps \\ 1.0e-6
      ) do
    ref = runtime!(:triplet_margin_loss, [a, p, n, margin, pnorm, eps])
    %BT{ref: ref, shape: [1], type: type}
  end

  # ── Linear Algebra ───────────────────────────────────────────────

  @spec matmul(BT.t(), BT.t()) :: BT.t()
  def matmul(%BT{ref: ref_a, shape: shape_a, type: type}, %BT{ref: ref_b, shape: shape_b}) do
    ref = runtime!(:matmul_tensor, [ref_a, ref_b])
    out_shape = matmul_output_shape(shape_a, shape_b)
    %BT{ref: ref, shape: out_shape, type: type}
  end

  @spec transpose(BT.t(), non_neg_integer(), non_neg_integer()) :: BT.t()
  def transpose(%BT{ref: ref, shape: shape, type: type}, dim0 \\ 0, dim1 \\ 1) do
    # The NIF transpose_tensor only supports 2D (swap dims 0 and 1).
    # For the general case, we convert to Nx, transpose, and convert back.
    if dim0 == 0 and dim1 == 1 do
      ref = runtime!(:transpose_tensor, [ref])
      new_shape = swap(shape, dim0, dim1)
      %BT{ref: ref, shape: new_shape, type: type}
    else
      # General case: use Nx transpose
      nx_type = burn_type_to_nx_type(type)

      nx_tensor =
        Nx.from_binary(runtime!(:tensor_to_binary, [ref]), nx_type)
        |> Nx.reshape(List.to_tuple(shape))

      transposed = Nx.transpose(nx_tensor, axes: swap_axes(length(shape), dim0, dim1))
      data = Nx.to_binary(transposed)
      new_shape = Tuple.to_list(Nx.shape(transposed))
      new_ref = runtime!(:new_tensor, [data, new_shape, Atom.to_string(type)])
      %BT{ref: new_ref, shape: new_shape, type: type}
    end
  end

  # ── Reductions ───────────────────────────────────────────────────

  @spec sum(BT.t(), [non_neg_integer()] | nil) :: BT.t()
  def sum(%BT{ref: ref, type: type}, _axes \\ nil) do
    ref = runtime!(:sum_tensor, [ref])
    %BT{ref: ref, shape: [1], type: type}
  end

  @spec mean(BT.t(), [non_neg_integer()] | nil) :: BT.t()
  def mean(%BT{ref: ref, type: type}, _axes \\ nil) do
    ref = runtime!(:mean_tensor, [ref])
    %BT{ref: ref, shape: [1], type: type}
  end

  # ── Shape Manipulation ───────────────────────────────────────────

  @spec reshape(BT.t(), [non_neg_integer()]) :: BT.t()
  def reshape(%BT{ref: ref, type: type}, shape) do
    ref = runtime!(:reshape_tensor, [ref, shape])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec softmax(BT.t(), integer()) :: BT.t()
  def softmax(%BT{ref: ref, shape: shape, type: type}, dim \\ -1) do
    ref = runtime!(:softmax_tensor, [ref, dim])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec layer_norm(BT.t(), integer(), float()) :: BT.t()
  def layer_norm(%BT{ref: ref, shape: shape, type: type}, dim \\ -1, eps \\ 1.0e-5) do
    ref = runtime!(:layer_norm_tensor, [ref, dim, eps])
    %BT{ref: ref, shape: shape, type: type}
  end

  @spec dropout(BT.t(), float(), boolean()) :: BT.t()
  def dropout(%BT{ref: ref, shape: shape, type: type}, prob \\ 0.5, training \\ true) do
    if training do
      ref = runtime!(:dropout, [ref, prob])
      %BT{ref: ref, shape: shape, type: type}
    else
      %BT{ref: ref, shape: shape, type: type}
    end
  end

  # ── Loss Functions ───────────────────────────────────────────────

  @spec cross_entropy(BT.t(), BT.t()) :: BT.t()
  def cross_entropy(%BT{ref: ref_pred, type: type}, %BT{ref: ref_target}) do
    # Numerically stable cross-entropy via Burn operations
    # log_softmax(pred) then negative log-likelihood
    ref = runtime!(:cross_entropy_loss, [ref_pred, ref_target])
    %BT{ref: ref, shape: [1], type: type}
  end

  @spec mse(BT.t(), BT.t()) :: BT.t()
  def mse(%BT{ref: ref_pred, type: type}, %BT{ref: ref_target}) do
    # MSE = mean((pred - target)^2)
    ref = runtime!(:mse_loss, [ref_pred, ref_target])
    %BT{ref: ref, shape: [1], type: type}
  end

  # ── Device Management ────────────────────────────────────────────

  @doc """
  Checks whether a GPU (CUDA/Metal/Vulkan) is available via the NIF.
  """
  @spec gpu_available?() :: boolean()
  def gpu_available? do
    runtime!(:gpu_available, [])
  end

  @doc """
  Returns the name of the active compute device.
  """
  @spec device_name() :: String.t()
  def device_name do
    runtime!(:device_name, [])
  rescue
    _ -> "NIF not loaded"
  end

  @doc """
  Returns information about the current compute device.
  """
  @spec device_info() :: map()
  def device_info do
    %{
      device: device_name(),
      gpu_available: gpu_available?(),
      backend: backend_name(),
      available_backends: ExBurn.CubeclBridge.available_backends()
    }
  end

  @spec to_gpu(BT.t()) :: BT.t()
  def to_gpu(%BT{ref: ref, shape: shape, type: type} = bt) do
    # The NIF places tensors on the compiled backend's device (GPU when a GPU
    # backend is built in, otherwise CPU) and always returns a valid tensor
    # resource — so refs stay usable for subsequent operations.
    try do
      new_ref = runtime!(:to_gpu, [ref])
      %BT{ref: new_ref, shape: shape, type: type}
    rescue
      _ ->
        bt
    end
  end

  @spec to_cpu(BT.t()) :: BT.t()
  def to_cpu(%BT{ref: ref, shape: shape, type: type}) do
    try do
      new_ref = runtime!(:to_cpu, [ref])
      %BT{ref: new_ref, shape: shape, type: type}
    rescue
      _ ->
        %BT{ref: ref, shape: shape, type: type}
    end
  end

  # ── GPU via ExCubecl fallback ────────────────────────────────────

  defp backend_name do
    name = device_name()

    cond do
      String.contains?(name, "CUDA") -> :cuda
      String.contains?(name, "Metal") -> :metal
      String.contains?(name, "Vulkan") -> :vulkan
      true -> :cpu
    end
  end

  # ── Memory ───────────────────────────────────────────────────────

  @spec free(BT.t()) :: :ok
  def free(%BT{ref: ref}), do: runtime!(:free_tensor, [ref])

  # ── Private Helpers ──────────────────────────────────────────────

  defp matmul_output_shape([m, _k], [_, n]), do: [m, n]
  defp matmul_output_shape([m], [n]), do: [m, n]

  defp matmul_output_shape(shape_a, shape_b) when length(shape_a) >= 2 and length(shape_b) >= 2 do
    m = Enum.at(shape_a, -2)
    n = List.last(shape_b)
    batch = Enum.drop(shape_a, -2)
    batch ++ [m, n]
  end

  defp swap(list, i, j) do
    vi = Enum.at(list, i)
    vj = Enum.at(list, j)
    list |> List.replace_at(i, vj) |> List.replace_at(j, vi)
  end

  # Full axis permutation swapping dim0/dim1 — Nx.transpose requires a
  # permutation whose length matches the rank.
  defp swap_axes(rank, dim0, dim1) when is_integer(rank) do
    Enum.map(0..(rank - 1), fn
      ^dim0 -> dim1
      ^dim1 -> dim0
      axis -> axis
    end)
  end
end
