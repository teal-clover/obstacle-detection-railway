"""
Note: This only links audio pad of demuxer.
A bit annoying to close.
"""

from dataclasses import dataclass

import gi

gi.require_version("Gst", "1.0")

from gi.repository import Gst  # noqa

# Initialize GStreamer
Gst.init(None)


@dataclass
class CustomData:
    pipeline: Gst.Element | None = None
    source: Gst.Element | None = None
    convert: Gst.Element | None = None
    resample: Gst.Element | None = None
    sink: Gst.Element | None = None


def pad_added_handler(src, new_pad, data):
    sink_pad = data.convert.get_static_pad("sink")
    new_pad_caps = new_pad.get_current_caps()
    new_pad_struct = new_pad_caps.get_structure(0)
    new_pad_type = new_pad_struct.get_name()

    print(f"Received new pad '{new_pad.get_name()}' from '{src.get_name()}':")

    if sink_pad.is_linked():
        print("We are already linked. Ignoring.")
        return

    if not new_pad_type.startswith("audio/x-raw"):
        print(f"It has type '{new_pad_type}' which is not raw audio. Ignoring.")
        return

    ret = new_pad.link(sink_pad)
    if ret != Gst.PadLinkReturn.OK:
        print(f"Type is '{new_pad_type}' but link failed.")
    else:
        print(f"Link succeeded (type '{new_pad_type}').")


def main():
    data = CustomData()
    data.source = Gst.ElementFactory.make("uridecodebin", "source")
    data.convert = Gst.ElementFactory.make("audioconvert", "convert")
    data.resample = Gst.ElementFactory.make("audioresample", "resample")
    data.sink = Gst.ElementFactory.make("autoaudiosink", "sink")

    data.pipeline = Gst.Pipeline.new("test-pipeline")

    if (
        not data.pipeline
        or not data.source
        or not data.convert
        or not data.resample
        or not data.sink
    ):
        print("Not all elements could be created.")
        return -1

    data.pipeline.add(data.source)
    data.pipeline.add(data.convert)
    data.pipeline.add(data.resample)
    data.pipeline.add(data.sink)

    if not data.convert.link(data.resample) or not data.resample.link(data.sink):
        print("Elements could not be linked.")
        return -1

    data.source.set_property(
        "uri", "https://gstreamer.freedesktop.org/data/media/sintel_trailer-480p.webm"
    )
    data.source.connect("pad-added", pad_added_handler, data)

    ret = data.pipeline.set_state(Gst.State.PLAYING)
    if ret == Gst.StateChangeReturn.FAILURE:
        print("Unable to set the pipeline to the playing state.")
        return -1

    bus = data.pipeline.get_bus()
    terminate = False

    while not terminate:
        msg = bus.timed_pop_filtered(
            Gst.CLOCK_TIME_NONE,
            Gst.MessageType.STATE_CHANGED | Gst.MessageType.ERROR | Gst.MessageType.EOS,
        )

        if msg:
            t = msg.type
            if t == Gst.MessageType.ERROR:
                err, debug_info = msg.parse_error()
                print(
                    f"Error received from element {msg.src.get_name()}: {err.message}"
                )
                print(f"Debugging information: {debug_info if debug_info else 'none'}")
                terminate = True
            elif t == Gst.MessageType.EOS:
                print("End-Of-Stream reached.")
                terminate = True
            elif t == Gst.MessageType.STATE_CHANGED:
                if msg.src == data.pipeline:
                    old_state, new_state, pending_state = msg.parse_state_changed()
                    print(
                        f"Pipeline state changed from {Gst.Element.state_get_name(old_state)} to {Gst.Element.state_get_name(new_state)}."
                    )
            else:
                print("Unexpected message received.")

    data.pipeline.set_state(Gst.State.NULL)
    return 0


if __name__ == "__main__":
    main()
