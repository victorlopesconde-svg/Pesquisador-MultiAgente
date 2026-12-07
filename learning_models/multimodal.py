#Alguns modelos podem retornar dados multimodais como parte de sua resposta. Se invocados para isso, o resultado AIMessageterá blocos de conteúdo com tipos multimodais.

response = model.invoke("Create a picture of a cat")
print(response.content_blocks)
# [
#     {"type": "text", "text": "Here's a picture of a cat"},
#     {"type": "image", "base64": "...", "mime_type": "image/jpeg"},
# ]