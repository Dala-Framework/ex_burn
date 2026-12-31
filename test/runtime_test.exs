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

  defmodule InvalidResponseRuntime do
    @behaviour ExBurn.Runtime

    @impl true
    def available_ops, do: [:weird]

    @impl true
    def handle(:weird, _args), do: :wat
  end

  defmodule RaisingErrorRuntime do
    @behaviour ExBurn.Runtime

    @impl true
    def available_ops, do: [:boom]

    @impl true
    def handle(:boom, _args), do: raise(ExBurn.Error, op: :boom, reason: :raised, details: nil)
  end

  defmodule RaisingRuntime do
    @behaviour ExBurn.Runtime

    @impl true
    def available_ops, do: [:boom]

    @impl true
    def handle(:boom, _args), do: raise("runtime exploded")
  end

  defmodule NonMapDetailsRuntime do
    @behaviour ExBurn.Runtime

    @impl true
    def available_ops, do: [:x]

    @impl true
    def handle(:x, _args),
      do: {:error, %ExBurn.Error{op: :x, reason: :bad, details: "ctx"}}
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

    test "resolves from map options and falls back for unknown input" do
      assert ExBurn.Runtime.resolve(%{runtime: MockRuntime}) == MockRuntime
      assert ExBurn.Runtime.resolve(%{}) == ExBurn.Runtime.BurnNif
      assert ExBurn.Runtime.resolve(:unexpected) == ExBurn.Runtime.BurnNif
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

    test "wraps invalid runtime responses" do
      assert {:error,
              %ExBurn.Error{
                op: :weird,
                reason: {:invalid_runtime_response, InvalidResponseRuntime, :wat},
                details: details
              }} =
               ExBurn.Runtime.execute(:weird, [], runtime: InvalidResponseRuntime)

      assert details.runtime == InvalidResponseRuntime
      assert details.arg_count == 0
    end

    test "normalizes raised ExBurn.Error and fills missing details" do
      assert {:error, %ExBurn.Error{op: :boom, reason: :raised, details: details}} =
               ExBurn.Runtime.execute(:boom, [1], runtime: RaisingErrorRuntime)

      assert details.runtime == RaisingErrorRuntime
      assert details.arg_count == 1
    end

    test "normalizes generic raised exceptions" do
      assert {:error, %ExBurn.Error{op: :boom, reason: "runtime exploded", details: details}} =
               ExBurn.Runtime.execute(:boom, [1, 2], runtime: RaisingRuntime)

      assert details.runtime == RaisingRuntime
      assert details.arg_count == 2
      assert details.exception == RuntimeError
    end

    test "preserves non-map error details as context" do
      assert {:error, %ExBurn.Error{op: :x, reason: :bad, details: details}} =
               ExBurn.Runtime.execute(:x, [], runtime: NonMapDetailsRuntime)

      assert details.context == "ctx"
      assert details.runtime == NonMapDetailsRuntime
    end
  end

  describe "execute!/3" do
    test "returns result on success and raises on error" do
      assert {:mock_add, 1, 2} =
               ExBurn.Runtime.execute!(:add_tensor, [1, 2], runtime: MockRuntime)

      assert_raise ExBurn.Error, fn ->
        ExBurn.Runtime.execute!(:missing_op, [], runtime: MockRuntime)
      end
    end
  end

  describe "supports?/2" do
    test "reports supported ops for resolved runtime" do
      assert ExBurn.Runtime.supports?(:add_tensor, runtime: MockRuntime)
      refute ExBurn.Runtime.supports?(:missing_op, runtime: MockRuntime)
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

    @tag :nif
    test "formats struct and opaque args in error details" do
      assert {:error, %ExBurn.Error{details: %{args: [%{type: "SomeStruct"}]}}} =
               ExBurn.Runtime.BurnNif.handle(:to_gpu, [%{__struct__: SomeStruct}])

      assert {:error, %ExBurn.Error{details: %{args: [:opaque]}}} =
               ExBurn.Runtime.BurnNif.handle(:to_gpu, [self()])
    end

    @tag :nif
    test "returns errors for invalid conv2d/random_uniform args" do
      assert {:error, reason} =
               ExBurn.Runtime.BurnNif.handle(:conv2d_tensor, [
                 make_ref(),
                 make_ref(),
                 [1, 1],
                 :valid
               ])

      assert reason != nil

      assert {:error, reason} =
               ExBurn.Runtime.BurnNif.handle(:random_uniform_tensor, [[1, 2], 0.0, 1.0, "nope"])

      assert reason != nil
    end
  end
end
