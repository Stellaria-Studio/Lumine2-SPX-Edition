"""Submit one PNG to the local BasicX server. No automatic input or retries."""
import argparse
import base64
from http.client import HTTPConnection
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('png',type=Path)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--tokens',type=int,choices=range(1,66),default=20,metavar='1..65')
    args = parser.parse_args()
    image = args.png.read_bytes()
    if not image.startswith(b'\x89PNG\r\n\x1a\n'):
        parser.error('Expected a PNG file')
    connection = HTTPConnection('127.0.0.1',args.port,timeout=180)
    try:
        connection.request('GET','/health')
        response = connection.getresponse()
        health = json.load(response)
        if response.status!=200 or health.get('status')!='ok':
            raise RuntimeError('Wait for the model to load')
        print(health['engine'],'context',health['max_len'])
        url = 'data:image/png;base64,'+base64.b64encode(image).decode()
        data = {'max_tokens':args.tokens,'messages':[
            {'role':'system','content':'Observe the frame. Stay idle when unsure.'},
            {'role':'user','content':[{'type':'image_url','image_url':{'url':url}}]}]}
        connection.request('POST','/v1/chat/completions',json.dumps(data),
                           headers={'Content-Type':'application/json'})
        response = connection.getresponse()
        result = json.load(response)
        if response.status!=200:
            raise RuntimeError(result.get('detail',response.status))
        print(result['usage'],result.get('_latency_ms'),'ms')
        print(repr(result['choices'][0]['message']['content']))
    finally:
        connection.close()


if __name__=='__main__':
    main()
