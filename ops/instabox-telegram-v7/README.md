# Alertas de Telegram para V7 en Instabox

La alerta usa el Top 10 **consolidado** del backtest V7 de la última publicación válida. Si al menos uno de los ganadores (La Granjita o Lotto Activo) aparece en el ranking, la racha vuelve a cero. Solo se cuentan turnos consecutivos, con ambas loterías completas, incluyendo el paso de un día al siguiente cuando no falta un turno. Lotto Activo Internacional no interviene.

Desde el cuarto fallo, se envía un aviso por cada nuevo turno fallido, mientras el siguiente turno no haya empezado. El mensaje incluye ganadores, Top 10 anterior y el ranking del siguiente turno tal como lo publicó V7. No se envían avisos históricos en lote. La racha no garantiza un acierto.

## Instalación administrativa

Usar un checkout separado de la rama de código, en `/data/workspace/testingprob/instabox-telegram-v7`. Desde la carpeta de este documento, verificar e instalar las unidades como el usuario del despliegue:

```sh
/data/workspace/testingprob/.venv/bin/python -B -m unittest -v
/data/workspace/testingprob/.venv/bin/python notify.py preview
systemd-analyze --user verify testingprob-telegram-v7.{service,timer} testingprob-telegram-v7-commands.service
install -m 644 testingprob-telegram-v7.{service,timer} testingprob-telegram-v7-commands.service ~/.config/systemd/user/
systemctl --user daemon-reload
```

El timer revisa `current` cada minuto. El servicio solo lee la publicación: no ejecuta análisis, no escribe en `current` ni participa en los pushes automáticos. No necesita instalar dependencias adicionales.

## Vincular el chat privado y activar

1. En Telegram, inicia una conversación con [@BotFather](https://t.me/BotFather) y usa `/newbot` para crear un bot dedicado. Guarda el token en privado.
2. En una sesión interactiva de Instabox, ejecuta el siguiente comando. Pega el token **solo** cuando aparezca el prompt oculto. Abre el nuevo bot en Telegram, pulsa **Iniciar** y envíale el código de vinculación que muestra el script. Vuelve a la terminal y pulsa Enter. El bot enviará un mensaje de prueba.

   ```sh
   /data/workspace/testingprob/.venv/bin/python /data/workspace/testingprob/instabox-telegram-v7/ops/instabox-telegram-v7/notify.py configure && systemctl --user enable --now testingprob-telegram-v7.timer
   ```

El token y destino quedan en un archivo de modo `0600` fuera de Git, en `~/.config/testingprob-telegram-v7/telegram.json`. No se necesitan comandos con el token como argumento ni pegarlo en un chat con terceros. Para rotar el token, detener primero `testingprob-telegram-v7-commands.service`, volver a ejecutar `configure` y reactivar el servicio de comandos. No usar un bot con webhook configurado.

## Consultar los últimos turnos por Telegram

El comando `/ultimos` devuelve hasta tres turnos completos de la última publicación válida de V7, del más reciente al más antiguo, con los dos ganadores y el acierto o fallo del Top 10. Solo responde al usuario del chat privado vinculado. Se ejecuta en un servicio independiente de las alertas, con una consulta de larga duración y reanudación automática si falla.

Después de vincular el bot:

```sh
python=/data/workspace/testingprob/.venv/bin/python
dir=/data/workspace/testingprob/instabox-telegram-v7/ops/instabox-telegram-v7
systemctl --user enable --now testingprob-telegram-v7-commands.service
"$python" -B "$dir/commands.py" register
```

`register` añade `/ultimos` al menú del chat vinculado. `commands.py preview` muestra la respuesta sin contactar con Telegram.

## Diagnóstico y parada

```sh
systemctl --user list-timers testingprob-telegram-v7.timer
TZ=America/Caracas journalctl --user -u testingprob-telegram-v7.service -n 30 --no-pager
TZ=America/Caracas journalctl --user -u testingprob-telegram-v7-commands.service -n 30 --no-pager
systemctl --user disable --now testingprob-telegram-v7.timer testingprob-telegram-v7-commands.service
```

`preview` no envía mensajes ni escribe estado. Si Telegram rechaza el envío se permite reintentar mientras el próximo turno todavía esté pendiente. Si no puede confirmarse que Telegram recibió la petición, no se vuelve a enviar ese turno automáticamente: la API no ofrece una clave de idempotencia. El estado de turnos ya intentados se conserva fuera de Git en el directorio de estado del servicio.
