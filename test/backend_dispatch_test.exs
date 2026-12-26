defmodule ExBurn.Backend.DispatchTest do
  use ExUnit.Case, async: true

  alias ExBurn.Backend.Dispatch

  test "exposes supported ops by category" do
    ops = Dispatch.supported_ops()
    assert :add in ops.binary_nif
    assert :negate in ops.unary_nif
    assert :equal in ops.binary_nx_fallback
    assert :sin in ops.unary_nx_fallback
    assert :dot in ops.special
  end

  test "resolves handler category for representative ops" do
    assert {:ok, :binary_nif} = Dispatch.handler_for(:add)
    assert {:ok, :unary_nif} = Dispatch.handler_for(:abs)
    assert {:ok, :binary_nx_fallback} = Dispatch.handler_for(:equal)
    assert {:ok, :unary_nx_fallback} = Dispatch.handler_for(:cos)
    assert {:ok, :special} = Dispatch.handler_for(:dot)
    assert :error = Dispatch.handler_for(:totally_unknown_op)
  end

  test "exposes raw op registries" do
    assert Keyword.has_key?(Dispatch.binary_nif_ops(), :add)
    assert Keyword.has_key?(Dispatch.unary_nif_ops(), :negate)
    assert Keyword.has_key?(Dispatch.nx_binary_ops(), :equal)
    assert Keyword.has_key?(Dispatch.nx_unary_ops(), :sin)
    assert :dot in Dispatch.special_ops()
  end
end
