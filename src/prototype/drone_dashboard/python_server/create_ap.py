import subprocess

SSID = "Pi-Drone"
PASSWORD = "raspberry123"  # must be at least 8 characters
INTERFACE = "wlan0"


def run_cmd(cmd):
    print(f"Running: {cmd}")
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
    )

    # Bring connection up
    run_cmd(f"nmcli connection up '{con_name}'")


if __name__ == "__main__":
    create_ap(SSID, PASSWORD, INTERFACE)
