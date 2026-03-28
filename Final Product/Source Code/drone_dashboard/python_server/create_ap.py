import subprocess

import os


def _load_dotenv(dotenv_path: str) -> None:
    """Minimal .env loader (KEY=VALUE lines).

    We avoid extra dependencies so this works on a fresh Pi.
    """
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except FileNotFoundError:
        return


_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_load_dotenv(os.path.join(_SCRIPT_DIR, ".env"))

SSID = "Pi-Drone"
PASSWORD = os.getenv("PASSWORD")
INTERFACE = os.getenv("INTERFACE")

def run_cmd(cmd, *, redact: str | None = None):
    shown = cmd if not redact else cmd.replace(redact, "******")
    print(f"Running: {shown}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print("Error:", result.stderr.strip())
    else:
        print("Output:", result.stdout.strip())
    return result


def delete_existing_connection(name):
    # Delete existing connection with same ID if it exists
    result = subprocess.run(
        f"nmcli -t -f NAME connection show", shell=True, capture_output=True, text=True
    )
    if result.returncode != 0:
        return
    conns = result.stdout.splitlines()
    if name in conns:
        run_cmd(f"nmcli connection delete '{name}'")


def create_ap(ssid, password, iface):
    # Connection name (can be same as SSID)
    con_name = ssid

    if password is None or len(password) < 8:
        raise ValueError("PASSWORD must be at least 8 characters")

    # Remove any existing connection with the same name
    delete_existing_connection(con_name)

    # Create Wi-Fi hotspot connection
    cmd = (
        f"nmcli connection add "
        f"type wifi "
        f"ifname {iface} "
        f"con-name '{con_name}' "
        f"autoconnect yes "
        f"ssid '{ssid}'"
    )
    run_cmd(cmd)

    # Set it to AP mode (Access Point)
    run_cmd(
        f"nmcli connection modify '{con_name}' "
        f"802-11-wireless.mode ap "
        f"ipv4.method shared "
        f"ipv6.method ignore"
    )

    # Set WPA2 password
    run_cmd(
        f"nmcli connection modify '{con_name}' "
        f"wifi-sec.key-mgmt wpa-psk "
        f"wifi-sec.psk '{password}'"
    , redact=password)

    # Bring connection up
    run_cmd(f"nmcli connection up '{con_name}'")


if __name__ == "__main__":
    create_ap(SSID, PASSWORD, INTERFACE)
