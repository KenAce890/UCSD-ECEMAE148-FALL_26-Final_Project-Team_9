"""Read a ROS 2 MCAP bag straight out of an uncompressed .tar, without extracting it.
open_bag(TAR) -> (reader, typestore); iter_msgs(reader, ts, topics) yields (topic, log_time_ns, msg)."""
import tarfile
from mcap.reader import make_reader
from rosbags.typesys import Stores, get_typestore


def open_bag(tar_path):
    tf = tarfile.open(tar_path, "r:")
    member = next(m for m in tf.getmembers() if m.name.endswith(".mcap"))
    f = tf.extractfile(member)  # seekable view into the tar, no copy
    return make_reader(f), get_typestore(Stores.ROS2_HUMBLE)


def iter_msgs(reader, ts, topics, start_ns=None, end_ns=None):
    for schema, channel, message in reader.iter_messages(topics=topics, start_time=start_ns, end_time=end_ns,
                                                         log_time_order=True):
        yield channel.topic, message.log_time, ts.deserialize_cdr(message.data, schema.name)
