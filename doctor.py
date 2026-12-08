"""Local readiness report and example MCP configuration. No capture, installs or remote calls."""
from pathlib import Path
import argparse, importlib.util, json, shutil, sys, platform
from deployment import Scope, preflight

def report(roots,allow_audio=False):
    scope=Scope(roots);server=Path(__file__).with_name('mcp_local.py').resolve();args=[str(server)]
    for r in scope.roots:args+=['--root',str(r)]
    if allow_audio:args+=['--allow-audio-content']
    return {'platform':platform.platform(),'python':sys.version.split()[0],'python_executable':sys.executable,'dependencies':{m:importlib.util.find_spec(m) is not None for m in ['numpy','scipy','torch','mcp','pyaudiowpatch']},'ffmpeg':shutil.which('ffmpeg'),'ffprobe':shutil.which('ffprobe'),'windows_capture_eligible':sys.platform=='win32' and importlib.util.find_spec('pyaudiowpatch') is not None,'capture_tested':False,'mcp_config':{'mcpServers':{'nativeear_local':{'command':sys.executable,'args':args}}},'warning':'Readiness only; this does not register a plugin, record audio, or establish that a specific host accepts audio content.'}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,action='append');p.add_argument('--allow-audio-content',action='store_true');p.add_argument('--media');p.add_argument('--assets');p.add_argument('--handoff');a=p.parse_args();r=report(a.root,a.allow_audio_content)
    if any([a.media,a.assets,a.handoff]):
        if not all([a.media,a.assets,a.handoff]):p.error('supply --media, --assets and --handoff together')
        r['project_preflight']=preflight(Scope(a.root),a.media,a.assets,a.handoff)
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
