import csv
import os
import subprocess
from ipaddress import ip_network
from pprint import pprint

from dotenv import dotenv_values as dotenvValues

currPath = os.path.abspath(os.path.curdir)

# Get available ips from config file
networkEnvPath = os.path.join(currPath, '../../config/network.env')
networkEnvPath = os.path.abspath(networkEnvPath)
networkEnv = dotenvValues(networkEnvPath)
wgNet = networkEnv['WG_NET']
wgMask = wgNet[wgNet.find('/'):]
wgPort = int(networkEnv['WG_PORT'])

availableIPs = list(ip_network(wgNet).hosts())
print(f'[*] Read available ips: {wgNet} from {networkEnvPath}')

# read hosts info
hostsEnvPath = os.path.join(currPath, '../../config/host/hostIP.csv')
hostsEnvPath = os.path.abspath(hostsEnvPath)
f = open(hostsEnvPath)

hostCSV = csv.reader(f)
hosts = {}
for hostname, ip in hostCSV:
    hosts[hostname] = ip
del hosts['hostname']
f.close()
print(f"[*] Read {len(hosts)} hosts from {hostsEnvPath}")

pprint(hosts)

# Generate wireguard config

wgConfigPath = os.path.join(currPath, '../../output/wireguardConfg')
wgConfigPath = os.path.abspath(wgConfigPath)

# generate wireguard public and private key
# forwarding = '# IP forwarding\n' \
#              'PreUp = sysctl -w net.ipv4.ip_forward=1\n'
forwarding = '# IP forwarding\n' \
             'PostUp = iptables -A FORWARD -i %i -j ACCEPT; iptables -t nat ' \
             '-A POSTROUTING -o ens3 -j MASQUERADE\n' \
             'PostDown = iptables -D FORWARD -i %i -j ACCEPT; iptables -t nat ' \
             '-D POSTROUTING -o ens3 -j MASQUERADE\n'
print('=' * 42)
print('hostname WireguardIP')
interfaces = {}
peers = {}

for i, (hostname, hostPubIp) in enumerate(hosts.items()):
    hostOutPath = os.path.join(wgConfigPath, hostname)
    os.system(f'mkdir -p {hostOutPath}')

    hostWGPrivateKeyPath = os.path.join(hostOutPath, 'private')
    os.system(f'touch {hostWGPrivateKeyPath} && chmod 600 {hostWGPrivateKeyPath}')
    os.system(f'wg genkey > {hostWGPrivateKeyPath}')
    privateKey = subprocess.check_output(['cat', hostWGPrivateKeyPath]).decode(
        "utf-8")[:-1]

    hostWGPublicKeyPath = os.path.join(hostOutPath, 'public')
    os.system(f'wg pubkey < {hostWGPrivateKeyPath} > {hostWGPublicKeyPath}')
    pubKey = subprocess.check_output(['cat', hostWGPublicKeyPath]).decode(
        "utf-8")[:-1]
    wgIP = availableIPs[i]
    print(hostname, wgIP)
    interface = (
        '[Interface]\n'
        f'PrivateKey = {privateKey}\n'
        f'Address = {wgIP}/24\n'
        f'ListenPort = {wgPort}\n'
    )
    interfaces[hostname] = interface
    peer = (
        '[Peer]\n'
        f'# {hostname}\n'
        f'PublicKey = {pubKey}\n'
    )
    if hostPubIp != '':
        peer += f'Endpoint = {hostPubIp}:{wgPort}\n'
    # peer += f'AllowedIPs = {wgIP}{wgMask}\n'
    peer += f'AllowedIPs = {wgIP}/32\n'
    peer += 'PersistentKeepalive = 15\n'
    peers[hostname] = peer

print('[!] Do you want to generate wireguard configs? (y/n): ')
doGenerate = input()

configs = {}
for hostname, _hostPubIp in hosts.items():
    hostOutPath = os.path.join(wgConfigPath, hostname)
    hostConfigPath = os.path.join(hostOutPath, 'wg0.conf')
    configs[hostname] = hostConfigPath

if doGenerate == 'y':
    print('[*] Generating ...')
    # generate configs
    print('=' * 42)
    for hostname, _hostPubIp in hosts.items():
        hostConfigPath = configs[hostname]
        f = open(hostConfigPath, 'w+')
        f.write('# /etc/wireguard/wg0.conf\n')
        f.write('# *** Automatically Generated ***\n')
        f.write(f'# *** For {hostname} Only ***\n\n')
        f.write(interfaces[hostname] + '\n')
        # f.write(forwarding + '\n')

        for peerHostname in hosts:
            if peerHostname == hostname:
                continue
            f.write(peers[peerHostname] + '\n')
        f.close()
        print(f'[*] Generated Wireguard config for {hostname}: {hostConfigPath} ')
    print('=' * 42)
    print('[!] Copy configs above to /etc/wireguard/wg0.conf of each host, '
          'respectively.')
else:
    print('[*] Skip generating.')

print('[!] Copy Wireguard config file to each host? (y/n):')
doCopy = input()
if doCopy == 'y':
    for hostname, _hostPubIp in hosts.items():
        print(f'[~] {hostname}')
        os.system(f'scp {configs[hostname]} {hostname}:')

print('[!] Configure for you? (y/n):')
i = input()
if i != 'y':
    print('[*] Bye.')
    exit(0)

print('[!] Are all the hosts running ubuntu? (y/n):')
i = input()
if i != 'y':
    print('[*] Make sure they are ubuntu. Bye.')
    exit(0)

print('[*] Configuring ...')
print('[!] Setup firewalld? (y/n):')
setupFWD = input()
for hostname, _hostPubIp in hosts.items():
    if hostname == 'laptop':
        continue
    if setupFWD == 'y':
        os.system(
            f'ssh {hostname} '
            '"sudo dpkg --remove --force-remove-reinstreq firewalld'
            ' ; sudo apt reinstall wireguard -y'
            ' && sudo apt install firewalld -y'
            ' && sudo firewall-cmd --permanent --zone=public'
            ' --add-port=22/tcp'
            ' && sudo firewall-cmd --permanent --zone=public'
            ' --add-port=22/tcp'
            ' --add-port=53/tcp'
            ' --add-port=3306/tcp'
            ' --add-port=4999/udp'
            ' --add-port=5000-5010/tcp'
            ' --add-port=5000-60000/tcp'
            ' && sudo firewall-cmd --reload'
            ' ; sudo firewall-cmd --state'
            ' ; sudo firewall-cmd --list-ports'
            ' && sudo systemctl enable firewalld'
            ' && sudo sysctl -w net.ipv4.ip_forward=1'
            ' && sudo wg-quick down /etc/wireguard/wg0.conf'
            ' ; sudo wg-quick up /etc/wireguard/wg0.conf"'
        )
    else:
        os.system(
            f'ssh {hostname} '
            '"sudo cp ~/wg0.conf /etc/wireguard/wg0.conf'
            ' && sudo wg-quick down /etc/wireguard/wg0.conf'
            ' ; sudo wg-quick up /etc/wireguard/wg0.conf"'
        )
    print(f'[*] {hostname} done.')
print('[*] Script finished.')
