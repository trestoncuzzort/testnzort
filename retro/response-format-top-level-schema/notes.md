The case follows the pull request, which names the top-level form as the cause and says it fixes issue 10732. The
request in the issue's first post is the nested OpenAI form; that form works on b12228 and is the control here.

On b12228 the reply is not free text. The top-level schema gives the same replies as an explicit empty schema:
`{}` at temperature 0, and an object with a random digit string as its key at temperature 1. With no
`response_format` at all the dice answers in bare digits.
