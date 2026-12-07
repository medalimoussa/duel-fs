"""Heat guard for the runs of the classifier study on this laptop: one thread, and a pause while the processor is hot.
The package temperature of this machine jumps by 20 to 30 degrees for a second when a fast core wakes up (a browser tab
is enough), so a decision is taken on the MEDIAN of several readings, not on one."""
import statistics
import sys
import time
from pathlib import Path

PAUSE_AT = 92.0                          # degrees Celsius (package temperature, median of the readings)


def temperature():
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (z / "type").read_text().strip() == "x86_pkg_temp":
                return int((z / "temp").read_text()) / 1000
        except OSError:
            pass
    return float("nan")


def steady(n=5, gap=1.0):
    r = []
    for i in range(n):
        r.append(temperature())
        if i < n - 1:
            time.sleep(gap)
    return statistics.median(r)


def cool(log=print):
    """Called between two rankings. One reading below PAUSE_AT: go on at once. Otherwise look for 4 s and wait (30 s at
    a time, doing nothing) while the median stays above PAUSE_AT. A wait adds no heat, so it can last; after three hours
    the run gives up (finished results are kept; the same command resumes)."""
    if not temperature() > PAUSE_AT:
        return 0
    waited = 0
    while True:
        t = steady()
        if not t > PAUSE_AT:
            if waited:
                log(f"processor back to {t:.0f} C after {waited} s: going on")
            return waited
        if waited == 0:
            log(f"processor at {t:.0f} C (median of 5 readings): waiting")
        if waited > 3 * 3600:
            log("the processor stayed hot for three hours: stopped")
            sys.exit(4)
        time.sleep(30)
        waited += 34
