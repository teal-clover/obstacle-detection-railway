from gi.repository import GLib, Gst  # type: ignore


def main() -> None:
    pipeline: Gst.Element
    bus: Gst.Bus
    message: Gst.Message | None

    # initialize gstreamer
    Gst.init(None)

    # create elements
    source = Gst.ElementFactory.make("videotestsrc", "source")
    sink = Gst.ElementFactory.make("autovideosink", "sink")

    # create empty pipeline
    pipeline = Gst.Pipeline.new("test-pipeline")

    if not pipeline or not source or not sink:
        print("Some elements was not created")
        return

    # build the pipeline
    pipeline.add(source)
    pipeline.add(sink)
    if not Gst.Element.link(source, sink):  # link order matters
        print("Elements could not be linked.")
        return

    # modify the sources's proprieties
    source.set_property("pattern", 0)

    # start playing
    ret = pipeline.set_state(Gst.State.PLAYING)

    if ret == Gst.StateChangeReturn.FAILURE:
        print("Unable to set the pipeline to playing state.")
        return

    # wait until error or eos (end)
    bus = pipeline.get_bus()
    message = bus.timed_pop_filtered(
        Gst.CLOCK_TIME_NONE,
        Gst.MessageType.ERROR | Gst.MessageType.EOS,  # somehow it combines both events
    )

    if message is not None:
        if message.type == Gst.MessageType.ERROR:
            err, debug_info = message.parse_error()
            print(
                f"Error received from element {message.src.get_name()}: {err.message}"
            )
            print(f"Debugging information: {debug_info if debug_info else 'none'}")
        elif message.type == Gst.MessageType.EOS:
            print("End-Of-Stream reached.")
        else:
            # We should not reach here because we only asked for ERRORs and EOS
            print("Unexpected message received.")
        return


if __name__ == "__main__":
    main()
