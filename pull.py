import requests
import json
import sys

def query_ollama(prompt, model="mistral"):
    url = "http://localhost:11434/api/generate"
    payload = {"model": model, "prompt": prompt}

    with requests.post(url, json=payload, stream=True) as r:
        r.raise_for_status()

        full_output = ""
        for line in r.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    # Print or process each partial response chunk
                    # print(data["response"], end="", flush=True)
                    full_output += data["response"]
                    if data.get("done"):
                        break
                except json.JSONDecodeError:
                    continue

        # print()  # newline after output
        return full_output


def main():
    prompt = sys.argv[1]
    default_model = "mistral"

    if len(sys.argv[2:]) > 0:
        models = sys.argv[2:]
    else:
       models = [default_model]

    responses = []
    for model in models:
        response = query_ollama(prompt)
        responses.append((model, response))

    for response in responses:
        print(response)

if __name__ == "__main__":
    main()
