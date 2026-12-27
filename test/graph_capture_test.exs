defmodule ExBurn.GraphCaptureTest do
  use ExUnit.Case

  test "unsupported runtime returns clear errors" do
    refute ExBurn.GraphCapture.supported?()
    assert {:error, msg1} = ExBurn.GraphCapture.begin_capture()
    assert {:error, msg2} = ExBurn.GraphCapture.end_capture()
    assert {:error, msg3} = ExBurn.GraphCapture.replay(%{}, [])
    assert msg1 =~ "not supported"
    assert msg2 =~ "not supported"
    assert msg3 =~ "not supported"
  end
end
