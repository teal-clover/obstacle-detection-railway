"""
Note: contains nvvideoconvert. Default decoder doesn't work on jetson.
"""

from typing import Optional

import gi
from dataclasses import dataclass, field

gi.require_version("Gst", "1.0")

from gi.repository import Gst  # type: ignore # noqa


@dataclass
class AudioData:
    pipeline: Optional[Gst.Pipeline] = field(default=None)
    source: Optional[Gst.Element] = field(default=None)
    convert: Optional[Gst.Element] = field(default=None)
    resample: Optional[Gst.Element] = field(default=None)
    sink: Optional[Gst.Element] = field(default=None)

    def validate_and_add_to_pipeline(self):
        if not all([self.pipeline, self.convert, self.resample, self.sink]):
            print("Not all audio elements could be created.")
            return -1

        for element in [self.convert, self.resample, self.sink]:
            self.pipeline.add(element)

        if not (self.convert.link(self.resample) and self.resample.link(self.sink)):
            print("Audio elements could not be linked.")
            return -1


@dataclass
class VideoData:
    pipeline: Optional[Gst.Pipeline] = field(default=None)
    source: Optional[Gst.Element] = field(default=None)
    convert: Optional[Gst.Element] = field(default=None)
    sink: Optional[Gst.Element] = field(default=None)

    def validate_and_add_to_pipeline(self):
        if not all([self.pipeline, self.convert, self.sink]):
            print("Not all video elements could be created.")
            return -1

        for element in [self.convert, self.sink]:
            self.pipeline.add(element)

        if not (self.convert.link(self.sink)):
            print("Video elements could not be linked.")
            return -1


def audio_pad_added_handler(
    src: Gst.Element, new_pad: Gst.Pad, data: AudioData
) -> None:
    new_pad_caps: Gst.Caps = new_pad.get_current_caps()
    new_pad_struct: Gst.Structure = new_pad_caps.get_structure(0)
    new_pad_type: str = new_pad_struct.get_name()

    print(f"Received new pad '{new_pad.get_name()}' from '{src.get_name()}':")

    if new_pad_type.startswith("audio/x-raw"):
        sink_pad = data.convert.get_static_pad("sink")
        if sink_pad.is_linked():
            print("Audio pad is already linked. Ignoring.")
            return

        ret = new_pad.link(sink_pad)
        if ret != Gst.PadLinkReturn.OK:
            print(f"Type is '{new_pad_type}' but link failed.")
        else:
            print(f"Audio link succeeded (type '{new_pad_type}').")


def video_pad_added_handler(
    src: Gst.Element, new_pad: Gst.Pad, data: VideoData
) -> None:
    new_pad_caps: Gst.Caps = new_pad.get_current_caps()
    new_pad_struct: Gst.Structure = new_pad_caps.get_structure(0)
    new_pad_type: str = new_pad_struct.get_name()

    print(f"Received new pad '{new_pad.get_name()}' from '{src.get_name()}':")

    if new_pad_type.startswith("video/x-raw"):
        sink_pad = data.convert.get_static_pad("sink")
        if sink_pad.is_linked():
            print("Video pad is already linked. Ignoring.")
            return

        ret = new_pad.link(sink_pad)
        if ret != Gst.PadLinkReturn.OK:
            print(f"Type is '{new_pad_type}' but link failed.")
        else:
            print(f"Video link succeeded (type '{new_pad_type}').")


def main() -> int:
    # Initialize GStreamer
    Gst.init(None)

    pipeline = Gst.Pipeline.new("test-pipeline")
    source = Gst.ElementFactory.make("uridecodebin", "source")

    audio_data = AudioData(
        source=source,
        convert=Gst.ElementFactory.make("audioconvert", "audioconvert"),
        resample=Gst.ElementFactory.make("audioresample", "audioresample"),
        sink=Gst.ElementFactory.make("autoaudiosink", "audiosink"),
        pipeline=pipeline,
    )

    video_data = VideoData(
        source=source,
        convert=Gst.ElementFactory.make("nvvideoconvert", "videoconvert"),
        sink=Gst.ElementFactory.make("autovideosink", "videosink"),
        pipeline=pipeline,
    )

    audio_data.validate_and_add_to_pipeline()
    video_data.validate_and_add_to_pipeline()
    pipeline.add(source)

    source.set_property(
        "uri", "https://gstreamer.freedesktop.org/data/media/sintel_trailer-480p.webm"
    )
    source.connect("pad-added", audio_pad_added_handler, audio_data)
    source.connect("pad-added", video_pad_added_handler, video_data)

    ret = pipeline.set_state(Gst.State.PLAYING)
    if ret == Gst.StateChangeReturn.FAILURE:
        print("Unable to set the pipeline to the playing state.")
        return -1

    bus = pipeline.get_bus()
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
                if msg.src == pipeline:
                    old_state, new_state, pending_state = msg.parse_state_changed()
                    print(
                        f"Pipeline state changed from {Gst.Element.state_get_name(old_state)} to {Gst.Element.state_get_name(new_state)}."
                    )
            else:
                print("Unexpected message received.")

    pipeline.set_state(Gst.State.NULL)
    return 0


if __name__ == "__main__":
    main()
