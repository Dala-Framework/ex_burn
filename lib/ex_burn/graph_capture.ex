defmodule ExBurn.GraphCapture do
  @moduledoc """
  Capability-gated graph capture API (Burn 0.22.x scope D).

  Current runtime does not expose a stable Burn graph capture/replay entrypoint
  through this NIF; APIs return explicit unsupported-capability errors.
  """

  @type handle :: map()

  @spec supported?() :: boolean()
  def supported?, do: false

  @spec begin_capture() :: {:error, String.t()}
  def begin_capture, do: unsupported()

  @spec end_capture() :: {:error, String.t()}
  def end_capture, do: unsupported()

  @spec replay(handle(), list()) :: {:error, String.t()}
  def replay(_handle, _inputs), do: unsupported()

  defp unsupported do
    {:error, "graph capture is not supported by the active ExBurn runtime/backend"}
  end
end
