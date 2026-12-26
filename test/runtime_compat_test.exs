defmodule ExBurn.RuntimeCompatTest do
  use ExUnit.Case, async: false

  defmodule MockRuntime do
    @behaviour ExBurn.Runtime

    @impl true
    def available_ops, do: [:add_tensor, :tensor_shape, :gpu_available, :device_name]

    @impl true
    def handle(:add_tensor, [a, b]), do: {:ok, {:added, a, b}}
    def handle(:tensor_shape, [ref]), do: {:ok, {:shape, ref}}
    def handle(:gpu_available, []), do: {:ok, false}
    def handle(:device_name, []), do: {:ok, "Mock Runtime"}
    def handle(op, _args), do: {:error, %ExBurn.Error{op: op, reason: :unsupported_operation}}
  end

  setup do
    previous = Application.get_env(:ex_burn, :runtime)

    on_exit(fn ->
      if previous do
        Application.put_env(:ex_burn, :runtime, previous)
      else
        Application.delete_env(:ex_burn, :runtime)
      end
    end)

    :ok
  end

  test "NifHelper delegates to configured runtime adapter" do
    Application.put_env(:ex_burn, :runtime, MockRuntime)
    assert {:ok, {:added, 1, 2}} == ExBurn.NifHelper.add_tensor(1, 2)
    assert {:ok, {:shape, :ref}} == ExBurn.NifHelper.tensor_shape(:ref)
  end

  test "BurnBridge delegates to configured runtime adapter for device calls" do
    Application.put_env(:ex_burn, :runtime, MockRuntime)
    assert ExBurn.NifHelper.gpu_available() == false
    assert ExBurn.NifHelper.device_name() == "Mock Runtime"
  end
end
