defmodule ExBurn.RuntimeTest do
  use ExUnit.Case, async: true

  defmodule MockRuntime do
    @behaviour ExBurn.Runtime

    @impl true
    def available_ops, do: [:add_tensor, :tensor_shape]

    @impl true
    def handle(:add_tensor, [a, b]), do: {:ok, {:mock_add, a, b}}
    def handle(:tensor_shape, [ref]), do: {:ok, {:mock_shape, ref}}
    def handle(op, _args), do: {:error, %ExBurn.Error{op: op, reason: :unsupported_operation}}
  end

  defmodule FailingRuntime do
    @behaviour ExBurn.Runtime

    @impl true
    def available_ops, do: [:add_tensor]

    @impl true
    def handle(:add_tensor, _args), do: {:error, "boom"}
  end

  describe "resolve/1" do
    test "defaults to BurnNif runtime" do
      assert ExBurn.Runtime.resolve() == ExBurn.Runtime.BurnNif
      assert ExBurn.Runtime.default() == ExBurn.Runtime.BurnNif
    end

    test "uses explicit runtime option" do
      assert ExBurn.Runtime.resolve(runtime: MockRuntime) == MockRuntime
    end

    test "uses application config when no explicit option" do
      previous = Application.get_env(:ex_burn, :runtime)

      try do
        Application.put_env(:ex_burn, :runtime, MockRuntime)
        assert ExBurn.Runtime.resolve([]) == MockRuntime
      after
        if previous do
          Application.put_env(:ex_burn, :runtime, previous)
        else
          Application.delete_env(:ex_burn, :runtime)
        end
      end
    end
  end

  describe "execute/3" do
    test "dispatches to selected runtime adapter" do
      assert {:ok, {:mock_add, 1, 2}} =
               ExBurn.Runtime.execute(:add_tensor, [1, 2], runtime: MockRuntime)
    end

    test "returns structured unsupported-operation error" do
      assert {:error, %ExBurn.Error{op: :missing_op, reason: :unsupported_operation}} =
               ExBurn.Runtime.execute(:missing_op, [], runtime: MockRuntime)
    end

    test "preserves operation context for adapter failures" do
      assert {:error, %ExBurn.Error{op: :add_tensor, reason: "boom", details: details}} =
               ExBurn.Runtime.execute(:add_tensor, [1, 2], runtime: FailingRuntime)

      assert details.runtime == FailingRuntime
      assert details.arg_count == 2
    end
  end

  describe "BurnNif adapter" do
    @tag :nif
    test "declares supported operations" do
      ops = ExBurn.Runtime.BurnNif.available_ops()
      assert :add_tensor in ops
      assert :tensor_shape in ops
      assert :gpu_available in ops
    end

    @tag :nif
    test "executes representative operation through default runtime" do
      {:ok, ref} = ExBurn.Runtime.execute(:new_tensor, [<<1.0::float-32-native>>, [1], "f32"])
      {:ok, shape} = ExBurn.Runtime.execute(:tensor_shape, [ref])
      assert shape == [1]
    end

    @tag :nif
    test "returns structured error for unsupported op" do
      assert {:error, %ExBurn.Error{op: :nope, reason: :unsupported_operation}} =
               ExBurn.Runtime.BurnNif.handle(:nope, [])
    end
  end
end
