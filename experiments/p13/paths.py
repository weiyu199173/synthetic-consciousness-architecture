"""Generate the frozen, previously unused paths for HOLDOUT.md."""
from hashlib import sha256

def paths():
    result = [int(sha256(f"p13-test-{i}".encode()).hexdigest(),16)%2147483646+1
              for i in range(32)]
    assert len(set(result))==32 and not set(result).intersection([0,11,23,47,71,97])
    return [0]+result

if __name__ == "__main__":
    print(",".join(map(str,paths())))
