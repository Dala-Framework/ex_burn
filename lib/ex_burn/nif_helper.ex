defmodule ExBurn.NifHelper do
  @moduledoc """
  Compatibility facade for tensor runtime calls.

  This module preserves the legacy `{:ok, result} | {:error, reason}` API while
  delegating execution to the configured `ExBurn.Runtime` adapter (default:
  `ExBurn.Runtime.BurnNif`).
  """

  alias ExBurn.Runtime

  # ── Tensor Creation ──────────────────────────────────────────────

  def new_tensor(data, shape, type), do: call(:new_tensor, [data, shape, type])
  def zeros_tensor(shape, type), do: call(:zeros_tensor, [shape, type])
  def ones_tensor(shape, type), do: call(:ones_tensor, [shape, type])
  def eye_tensor(size, _type), do: call(:eye_tensor, [size, :f32])
  def iota_tensor(shape, axis, _type), do: call(:iota_tensor, [shape, axis, :f32])

  # ── Tensor Inspection ────────────────────────────────────────────

  def tensor_shape(ref), do: call(:tensor_shape, [ref])
  def tensor_to_binary(ref), do: call(:tensor_to_binary, [ref])

  # ── Arithmetic ───────────────────────────────────────────────────

  def add_tensor(a, b), do: call(:add_tensor, [a, b])
  def sub_tensor(a, b), do: call(:sub_tensor, [a, b])
  def mul_tensor(a, b), do: call(:mul_tensor, [a, b])
  def div_tensor(a, b), do: call(:div_tensor, [a, b])
  def neg_tensor(a), do: call(:neg_tensor, [a])
  def abs_tensor(a), do: call(:abs_tensor, [a])
  def exp_tensor(a), do: call(:exp_tensor, [a])
  def log_tensor(a), do: call(:log_tensor, [a])
  def sqrt_tensor(a), do: call(:sqrt_tensor, [a])
  def pow_tensor(a, exp), do: call(:pow_tensor, [a, exp])
  def sigmoid_tensor(a), do: call(:sigmoid_tensor, [a])
  def tanh_tensor(a), do: call(:tanh_tensor, [a])
  def relu_tensor(a), do: call(:relu_tensor, [a])
  def silu_tensor(a), do: call(:silu_tensor, [a])
  def mish_tensor(a), do: call(:mish_tensor, [a])
  def log_sigmoid_tensor(a), do: call(:log_sigmoid_tensor, [a])

  def hard_tanh_tensor(a, min_val \\ -1.0, max_val \\ 1.0),
    do: call(:hard_tanh_tensor, [a, min_val, max_val])

  def threshold_tensor(a, threshold, value), do: call(:threshold_tensor, [a, threshold, value])

  def rrelu_tensor(a, lower \\ 0.125, upper \\ 1.0 / 3.0, training \\ false),
    do: call(:rrelu_tensor, [a, lower, upper, training])

  def hypot_tensor(a, b), do: call(:hypot_tensor, [a, b])

  def cosine_similarity(a, b, dim \\ -1, eps \\ 1.0e-8),
    do: call(:cosine_similarity, [a, b, dim, eps])

  def pairwise_distance(a, b, p \\ 2.0, eps \\ 1.0e-6, keepdim \\ false),
    do: call(:pairwise_distance, [a, b, p, eps, keepdim])

  def triplet_margin_loss(anchor, positive, negative, margin \\ 1.0, p \\ 2.0, eps \\ 1.0e-6),
    do: call(:triplet_margin_loss, [anchor, positive, negative, margin, p, eps])

  # ── Reductions ───────────────────────────────────────────────────

  def sum_tensor(a), do: call(:sum_tensor, [a])
  def mean_tensor(a), do: call(:mean_tensor, [a])
  def max_tensor(a), do: call(:max_tensor, [a])
  def min_tensor(a), do: call(:min_tensor, [a])

  # ── Linear Algebra ───────────────────────────────────────────────

  def matmul_tensor(a, b), do: call(:matmul_tensor, [a, b])
  def transpose_tensor(a), do: call(:transpose_tensor, [a])
  def dot_tensor(a, b), do: call(:dot_tensor, [a, b])

  # ── Shape Manipulation ───────────────────────────────────────────

  def reshape_tensor(a, shape), do: call(:reshape_tensor, [a, shape])
  def broadcast_tensor(a, shape), do: call(:broadcast_tensor, [a, shape])
  def concat_tensor(a, b), do: call(:concat_tensor, [a, b])

  # ── Device Management ────────────────────────────────────────────

  def gpu_available do
    case Runtime.execute(:gpu_available, []) do
      {:ok, value} -> value
      {:error, _} -> false
    end
  end

  def device_name do
    case Runtime.execute(:device_name, []) do
      {:ok, value} -> value
      {:error, _} -> "Unknown"
    end
  end

  def to_gpu(tensor), do: call(:to_gpu, [tensor])
  def to_cpu(tensor), do: call(:to_cpu, [tensor])

  # ── Memory ───────────────────────────────────────────────────────

  def free_tensor(ref) do
    case Runtime.execute(:free_tensor, [ref]) do
      {:ok, value} -> value
      {:error, %ExBurn.Error{reason: reason}} -> {:error, reason}
      {:error, reason} -> {:error, reason}
    end
  end

  # ── Neural Network ───────────────────────────────────────────────

  def softmax_tensor(a, dim), do: call(:softmax_tensor, [a, dim])
  def layer_norm_tensor(a, dim, eps), do: call(:layer_norm_tensor, [a, dim, eps])

  # ── Autodiff ────────────────────────────────────────────────────

  def backward_tensor(a) do
    case Runtime.execute(:backward_tensor, [a]) do
      {:ok, value} -> value
      {:error, %ExBurn.Error{reason: reason}} -> {:error, normalize_reason(reason)}
      {:error, reason} -> {:error, normalize_reason(reason)}
    end
  end

  def grad_tensor(tensor, var), do: call(:grad_tensor, [tensor, var])

  # ── Loss Functions ──────────────────────────────────────────────

  def cross_entropy_loss(pred, target), do: call(:cross_entropy_loss, [pred, target])
  def mse_loss(pred, target), do: call(:mse_loss, [pred, target])

  # ── Regularization ──────────────────────────────────────────────

  def dropout(tensor, prob), do: call(:dropout, [tensor, prob])

  # ── Random ──────────────────────────────────────────────────────

  def random_tensor(shape, type, low, high), do: call(:random_tensor, [shape, type, low, high])

  # ── Convolution ─────────────────────────────────────────────────

  def conv2d_tensor(input_ref, kernel_ref, stride, padding),
    do: call(:conv2d_tensor, [input_ref, kernel_ref, stride, padding])

  # ── Private ──────────────────────────────────────────────────────

  defp call(op, args) do
    case Runtime.execute(op, args) do
      {:ok, result} -> {:ok, result}
      {:error, %ExBurn.Error{reason: reason}} -> {:error, normalize_reason(reason)}
      {:error, reason} -> {:error, normalize_reason(reason)}
    end
  end

  defp normalize_reason(%ExBurn.Error{} = error), do: ExBurn.Error.message(error)
  defp normalize_reason(reason) when is_binary(reason), do: reason
  defp normalize_reason(reason), do: reason
end
