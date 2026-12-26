defmodule ExBurn.Defn.Compiler.Dispatch do
  @moduledoc """
  Explicit operation dispatch registry for `ExBurn.Defn.Compiler`.

  The compiler still evaluates many ops through specialized handlers in
  `ExBurn.Defn.Compiler`, but this registry makes supported/known operation
  categories explicit for extension and testing.
  """

  @special_ops [
    :parameter,
    :elem,
    :attach_token,
    :cond,
    :while,
    :hook,
    :token,
    :block,
    :runtime_call,
    :fun,
    :metadata,
    :tensor,
    :constant
  ]
  @binary_ops [
    :add,
    :subtract,
    :multiply,
    :divide,
    :pow,
    :remainder,
    :quotient,
    :atan2,
    :min,
    :max,
    :equal,
    :not_equal,
    :greater,
    :less,
    :greater_equal,
    :less_equal,
    :logical_and,
    :logical_or,
    :logical_xor,
    :bitwise_and,
    :bitwise_or,
    :bitwise_xor,
    :left_shift,
    :right_shift
  ]
  @unary_ops [
    :negate,
    :abs,
    :exp,
    :log,
    :sqrt,
    :sigmoid,
    :tanh,
    :sin,
    :cos,
    :tan,
    :asin,
    :acos,
    :atan,
    :sinh,
    :cosh,
    :tanh,
    :asinh,
    :acosh,
    :atanh,
    :erf,
    :erfc,
    :erf_inv,
    :rsqrt,
    :cbrt,
    :expm1,
    :log1p,
    :floor,
    :ceil,
    :round,
    :sign,
    :bitwise_not,
    :logical_not,
    :is_nan,
    :is_infinity,
    :conjugate,
    :real,
    :imag,
    :count_leading_zeros,
    :population_count
  ]
  @shape_ops [
    :reshape,
    :transpose,
    :broadcast,
    :squeeze,
    :pad,
    :slice,
    :concatenate,
    :stack,
    :reverse,
    :take,
    :put_slice,
    :gather,
    :indexed_add,
    :indexed_put,
    :scatter_window_max,
    :scatter_window_min,
    :select,
    :conv,
    :dot,
    :outer
  ]
  @reduction_ops [
    :sum,
    :product,
    :reduce_max,
    :reduce_min,
    :argmax,
    :argmin,
    :all,
    :any,
    :reduce,
    :window_sum,
    :window_max,
    :window_min,
    :window_product,
    :window_reduce
  ]
  @creation_ops [:eye, :iota, :from_binary]

  @spec supported_ops() :: %{atom() => [atom()]}
  def supported_ops do
    %{
      special: @special_ops,
      binary: @binary_ops,
      unary: @unary_ops,
      shape: @shape_ops,
      reduction: @reduction_ops,
      creation: @creation_ops
    }
  end

  @spec handler_for(atom()) :: {:ok, atom()} | :error
  def handler_for(op) do
    cond do
      op in @special_ops -> {:ok, :special}
      op in @binary_ops -> {:ok, :binary}
      op in @unary_ops -> {:ok, :unary}
      op in @shape_ops -> {:ok, :shape}
      op in @reduction_ops -> {:ok, :reduction}
      op in @creation_ops -> {:ok, :creation}
      true -> :error
    end
  end
end
