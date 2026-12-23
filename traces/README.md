# Testbed Traces

Benign network traces recorded on the maritime testbed. They cover two of the
three protocol layers the testbed implements: **CAN bus (NMEA 2000)** and
**Ethernet**. They contain normal device operation and operator-issued commands
only. No attack traffic, exploit payloads, or malware are included.

| Layer | Folder | Recordings | Volume |
|---|---|---:|---|
| CAN bus (NMEA 2000) | [`can_nmea2000/`](can_nmea2000/) | 33 | 36,525 frames |
| Ethernet | [`ethernet/`](ethernet/) | 2 | 253,784 packets, about 2.4 hours |

All traces were scrubbed before release (see [Scrubbing](#scrubbing)).

---

## `can_nmea2000/` : NMEA 2000 (CAN bus) recordings

Raw CAN frames from the testbed's NMEA 2000 backbone (36,525 frames in
33 recordings). Each recording captures one operation on the boat's
digital switching system, repeated up to three times, plus baseline traffic with
no command issued. They are the recordings used to reverse engineer the
switching commands.

Two recording tools were used, so there are two formats.

### `raspberry_pi/`: 28 recordings, 11,343 frames

Recorded on a Raspberry Pi attached to the bus with `candump`-style output.
There are no timestamps. One frame per line:

```
  can0  1DEFFF03   [8]  80 11 30 99 3F 19 80 1A
        ^ 29-bit ID  ^len ^ data bytes (hex)
```

| File | What it captures | Frames | Duration |
|---|---|---:|---:|
| `anchordown.txt` | Anchor-down command | 237 | n/a |
| `anchordown2.txt` | Anchor-down command | 175 | n/a |
| `anchordown3.txt` | Anchor-down command | 164 | n/a |
| `anchordownoff.txt` | Anchor-down command released (off) | 188 | n/a |
| `anchordownoff2.txt` | Anchor-down command released (off) | 104 | n/a |
| `anchordownoff3.txt` | Anchor-down command released (off) | 110 | n/a |
| `anchorup.txt` | Anchor-up command | 145 | n/a |
| `anchorup2.txt` | Anchor-up command | 133 | n/a |
| `anchorup3.txt` | Anchor-up command | 131 | n/a |
| `closedoor.txt` | Door-close command | 107 | n/a |
| `closedoor2.txt` | Door-close command | 127 | n/a |
| `closedoor3.txt` | Door-close command | 117 | n/a |
| `horn.txt` | Horn activation | 106 | n/a |
| `horn2.txt` | Horn activation | 110 | n/a |
| `horn3.txt` | Horn activation | 118 | n/a |
| `normal.txt` | Baseline: no commands issued | 208 | n/a |
| `normal2.txt` | Baseline: no commands issued | 192 | n/a |
| `normal3.txt` | Baseline: no commands issued | 197 | n/a |
| `opendoor.txt` | Door-open command | 116 | n/a |
| `opendoor2.txt` | Door-open command | 119 | n/a |
| `opendoor3.txt` | Door-open command | 116 | n/a |
| `trying_light.txt` | Exploratory capture while probing the lighting circuit | 7,615 | n/a |
| `turnlightoff.txt` | Light switched off | 120 | n/a |
| `turnlightoff2.txt` | Light switched off | 118 | n/a |
| `turnlightoff3.txt` | Light switched off | 125 | n/a |
| `turnlighton.txt` | Light switched on | 109 | n/a |
| `turnlighton2.txt` | Light switched on | 118 | n/a |
| `turnlighton3.txt` | Light switched on | 118 | n/a |

The numbered files (`2`, `3`) are repeats of the same operation.

### `network_script/`: 5 recordings, 25,182 frames

Recorded with the network-side sniffing script, which timestamps each frame and
marks its direction (`R` = received from the bus, `T` = transmitted by the
recording host). One frame per line:

```
00:03:02.004 R 1DEFFF04 C0 0D E5 98 10 17 04 04
^ elapsed time  ^dir ^ 29-bit ID ^ data bytes (hex)
```

| File | What it captures | Frames | Duration |
|---|---|---:|---:|
| `canbus.txt` | Passive bus capture with the network-side script (no command issued) | 2,586 | 11.8 s |
| `turnlightoff2_network.txt` | Light switched off | 4,932 | 23.8 s |
| `turnlightoff_network.txt` | Light switched off | 6,603 | 30.1 s |
| `turnlighton2_network.txt` | Light switched on | 5,029 | 22.0 s |
| `turnlighton_network.txt` | Light switched on | 6,032 | 26.7 s |

### Reading the CAN files

The 29-bit identifier carries the NMEA 2000 priority, PGN, and source address
(`PGN = (ID >> 8) & 0x3FFFF` for PDU2 messages; for PDU1 messages the low byte
of the PGN field is the destination address). Multi-frame messages use
fast-packet framing, where the first data byte is a sequence and frame counter.
Most traffic is manufacturer-proprietary (PGN 126720) and the standard rudder,
heading, and attitude PGNs.

---

## `ethernet/` : Ethernet captures

Two packet captures (`.pcapng`) taken on the testbed's Ethernet network. They
show the traffic of the networked marine equipment on the bench: multifunction
displays and other networked units running vendor Linux-based marine OS builds
(versions 2.6.3 and 3.1.20 appear in the LLDP announcements), plus a Windows
host on the same network.

| File | Packets | Duration | Notes |
|---|---:|---:|---|
| `ethernet_capture_1_short.pcapng` | 35,078 | about 6 minutes | Short capture with a good mix of every device type; the easiest one to open and read |
| `ethernet_capture_2_long.pcapng` | 218,706 | about 2.2 hours | Long capture of steady-state operation, useful for periodic and discovery traffic |

What is in them:

- **Device discovery and announcements:** LLDP (device identity and OS build),
  mDNS service advertisements, SSDP/UPnP.
- **Vendor marine network traffic:** the vendor's proprietary multicast data
  streams between displays and sensors, and its device-management traffic.
- **Web and management traffic:** HTTP between the Windows host and the
  device web interfaces, DNS, ARP, ICMPv6, and IGMP.

They are not IEC 61162-450 captures. They show the Ethernet segment as it runs
on the testbed's actual equipment, and they open directly in Wireshark.

---

## Scrubbing

Identifying information was removed with a deterministic script that keeps the
packet and frame structure, sizes, ordering, and timing intact.

**Ethernet:**
- MAC addresses (including the MAC-derived part of IPv6 link-local addresses)
  replaced with generic locally administered addresses.
- Device serial numbers, device UUIDs, hostnames, and the name of the
  Windows host replaced with generic stand-ins.
- Packets from one unrelated host on a different network removed.
- Payloads of the vendor's proprietary multicast data streams zeroed after the
  16-byte header (lengths and timing kept).
- IP, UDP, and TCP checksums recomputed.

**CAN:**
- The unique-number field of every ISO Address Claim (PGN 60928) cleared.
- Serial-number strings in Product Information messages (PGN 126996) zeroed.

We found no GPS positions, vessel names, or owner information in the traces.
