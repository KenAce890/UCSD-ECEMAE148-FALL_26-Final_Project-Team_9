"""Print one decoded message per topic of a rosbag2 MCAP (types from the bag's own schemas)."""
import sys
from pathlib import Path
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
with AnyReader([Path(sys.argv[1])], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as r:
    seen = set()
    for c, t, raw in r.messages():
        if c.topic in seen: continue
        seen.add(c.topic)
        m = r.deserialize(raw, c.msgtype)
        print(c.topic, c.msgtype, str(m)[:420].replace("\n", " "))
        if len(seen) == len(r.connections): break
