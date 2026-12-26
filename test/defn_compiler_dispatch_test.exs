defmodule ExBurn.Defn.Compiler.DispatchTest do
  use ExUnit.Case, async: true

  alias ExBurn.Defn.Compiler.Dispatch

  test "exposes supported defn op categories" do
    ops = Dispatch.supported_ops()
    assert :add in ops.binary
    assert :sum in ops.reduction
    assert :reshape in ops.shape
    assert :parameter in ops.special
  end

  test "resolves handler category for representative ops" do
    assert {:ok, :binary} = Dispatch.handler_for(:add)
    assert {:ok, :unary} = Dispatch.handler_for(:exp)
    assert {:ok, :reduction} = Dispatch.handler_for(:sum)
    assert {:ok, :shape} = Dispatch.handler_for(:transpose)
    assert {:ok, :special} = Dispatch.handler_for(:while)
    assert :error = Dispatch.handler_for(:not_a_real_op)
  end
end
