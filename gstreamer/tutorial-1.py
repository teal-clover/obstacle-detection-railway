import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # type: ignore # noqa


def main():
    pipeline: Gst.Element
    bus: Gst.Bus
    message: Gst.Message

    # initialize gstreamer
    Gst.init(None)
    # build pipeline
    pipeline = Gst.parse_launch(
        "playbin uri=https://gstreamer.freedesktop.org/data/media/sintel_trailer-480p.webm"
    )

    # start playing
    pipeline.set_state(Gst.State.PLAYING)

    # wait until error or eos (end)
    bus = pipeline.get_bus()
    message = bus.timed_pop_filtered(
        Gst.CLOCK_TIME_NONE,
        Gst.MessageType.ERROR | Gst.MessageType.EOS,  # somehow it combines both events
    )

    # error handling
    if message.type == Gst.MessageType.ERROR:
        print("Wow! An error occured!")
        pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()
