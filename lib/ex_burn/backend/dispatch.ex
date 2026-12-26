defmodule ExBurn.Backend.Dispatch do
  @moduledoc """
  Explicit operation dispatch registry for `ExBurn.Backend`.

  Groups supported Nx backend operations by category so the supported surface is
  discoverable and extension points are centralized.
  """

  @binary_nif_ops [
    add: :add_tensor,
    subtract: :sub_tensor,
    multiply: :mul_tensor,
    divide: :div_tensor,
    pow: :pow_tensor
  ]

  @unary_nif_ops [
    negate: :neg_tensor,
    abs: :abs_tensor,
    exp: :exp_tensor,
    log: :log_tensor,
    sqrt: :sqrt_tensor,
    sigmoid: :sigmoid_tensor,
    tanh: :tanh_tensor
  ]

  @nx_binary_ops [
    atan2: :atan2,
    min: :min,
    max: :max,
    bitwise_and: :bitwise_and,
    bitwise_or: :bitwise_or,
    bitwise_xor: :bitwise_xor,
    left_shift: :left_shift,
    right_shift: :right_shift,
    equal: :equal,
    not_equal: :not_equal,
    greater: :greater,
    less: :less,
    greater_equal: :greater_equal,
    less_equal: :less_equal,
    logical_and: :logical_and,
    logical_or: :logical_or,
    logical_xor: :logical_xor
  ]

  @nx_unary_ops [
    acos: :acos,
    acosh: :acosh,
    asin: :asin,
    asinh: :asinh,
    atan: :atan,
    atanh: :atanh,
    cbrt: :cbrt,
    ceil: :ceil,
    conjugate: :conjugate,
    cos: :cos,
    cosh: :cosh,
    erf: :erf,
    erfc: :erfc,
    erf_inv: :erf_inv,
    expm1: :expm1,
    floor: :floor,
    log1p: :log1p,
    rsqrt: :rsqrt,
    sin: :sin,
    sinh: :sinh,
    tan: :tan,
    bitwise_not: :bitwise_not,
    round: :round,
    sign: :sign,
    count_leading_zeros: :count_leading_zeros,
    population_count: :population_count,
    real: :real,
    imag: :imag,
    is_nan: :is_nan,
    is_infinity: :is_infinity
  ]

  @special_ops [
    :remainder,
    :quotient,
    :dot,
    :transpose,
    :reshape,
    :squeeze,
    :broadcast,
    :pad,
    :slice,
    :concatenate,
    :stack,
    :reverse,
    :select,
    :random_uniform,
    :random_normal,
    :sum,
    :product,
    :reduce_max,
    :reduce_min,
    :argmax,
    :argmin,
    :all,
    :any,
    :window_sum,
    :window_max,
    :window_min,
    :window_product,
    :window_reduce,
    :window_scatter_max,
    :window_scatter_min,
    :indexed_add,
    :indexed_put,
    :put_slice,
    :sort,
    :argsort,
    :fft,
    :ifft,
    :triangular_solve
  ]

  @spec binary_nif_ops() :: keyword(atom())
  def binary_nif_ops, do: @binary_nif_ops

  @spec unary_nif_ops() :: keyword(atom())
  def unary_nif_ops, do: @unary_nif_ops

  @spec nx_binary_ops() :: keyword(atom())
  def nx_binary_ops, do: @nx_binary_ops

  @spec nx_unary_ops() :: keyword(atom())
  def nx_unary_ops, do: @nx_unary_ops

  @spec special_ops() :: [atom()]
  def special_ops, do: @special_ops

  @doc "Returns explicit supported backend operation names grouped by category."
  @spec supported_ops() :: %{atom() => [atom()]}
  def supported_ops do
    %{
      binary_nif: Keyword.keys(@binary_nif_ops),
      unary_nif: Keyword.keys(@unary_nif_ops),
      binary_nx_fallback: Keyword.keys(@nx_binary_ops),
      unary_nx_fallback: Keyword.keys(@nx_unary_ops),
      special: @special_ops
    }
  end

  @doc "Returns the handler category for a backend operation, if known."
  @spec handler_for(atom()) :: {:ok, atom()} | :error
  def handler_for(op) do
    cond do
      Keyword.has_key?(@binary_nif_ops, op) -> {:ok, :binary_nif}
      Keyword.has_key?(@unary_nif_ops, op) -> {:ok, :unary_nif}
      Keyword.has_key?(@nx_binary_ops, op) -> {:ok, :binary_nx_fallback}
      Keyword.has_key?(@nx_unary_ops, op) -> {:ok, :unary_nx_fallback}
      op in @special_ops -> {:ok, :special}
      true -> :error
    end
  end
end
