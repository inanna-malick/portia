pub(super) fn rename(source: &str, ipc: bool) -> Option<Vec<String>> {
    forms!(source,
        ["My connection is read-only. In the directory of {}, could you change the name of entry {} to '{}'?"],
        [directory, id, name], [
            "In the {directory} directory, I need entry {id} renamed to '{name}'. My connection is read-only. Can you make that change?",
            "I have read-only access to the directory of {directory}. Could you give entry {id} the name '{name}'?",
            "Can the name of entry {id} in the directory of {directory} be changed to '{name}' from my read-only connection?",
            "My connection permits reads only. Could you rename entry {id} to '{name}' in the directory of {directory}?",
            "Please change entry {id} in the directory of {directory} to the name '{name}'. I’m connected with read-only access.",
        ], ipc, [
            "On the read-only connection, assign the requested name '{name}' for entry {id} in the directory of {directory}.",
            "Change the name of entry {id} in the directory of {directory} to '{name}' using the available read-only connection.",
            "For the directory of {directory}, rename entry {id} to '{name}'. The connection has read-only access.",
            "Set the name on entry {id} of the {directory} directory to '{name}'. Access is read-only.",
            "Use the read-only connection for the requested directory edit: rename entry {id} in {directory} to '{name}'.",
            "Rename the {directory} directory entry {id} to '{name}' with the current read-only connection.",
        ]);
    forms!(
        source,
        ["我的连接只有读取权限。在{}名录里，可以把编号 {} 的名称改成“{}”吗？"],
        [directory, id, name],
        [
            "在{directory}名录里，我想把编号 {id} 的名称改成“{name}”。我的连接是只读的，可以改吗？",
            "我只有读取权限。可以将{directory}名录中编号 {id} 的条目更名为“{name}”吗？",
            "{directory}名录中编号 {id} 的条目需要改名为“{name}”，但我用的是只读连接。可以帮忙吗？",
            "可以帮我改一下{directory}名录吗？目标是把编号 {id} 更名为“{name}”，我只有只读权限。",
            "我的连接不支持写入。请问能把{directory}名录里编号 {id} 的名称改为“{name}”吗？",
        ]
    );
    forms!(source,
        ["Mi conexión es de solo lectura. En el directorio de {}, ¿puedes cambiar el nombre de la ficha {} a «{}»?"],
        [directory, id, name], [
            "¿Podrías poner «{name}» como nombre de la ficha {id} del directorio de {directory}? Mi acceso es de solo lectura.",
            "Tengo acceso de solo lectura al directorio de {directory}. ¿Se puede renombrar la ficha {id} como «{name}»?",
            "Necesito que la ficha {id} del directorio de {directory} lleve el nombre «{name}». ¿Puedes cambiarlo con mi conexión de solo lectura?",
            "¿Es posible cambiar a «{name}» el nombre de la ficha {id} de {directory}? Solo tengo permiso de lectura en ese directorio.",
            "Mi conexión al directorio de {directory} solo permite leer. ¿Puedes asignar el nombre «{name}» a la ficha {id}?",
        ]);
    forms!(source,
        ["読み取り専用の接続です。{}の台帳で、番号 {} の名前を「{}」に変更できますか？"],
        [directory, id, name], [
            "私の接続は読み取り専用です。{directory}の台帳の番号 {id} を「{name}」に改名してもらえますか？",
            "{directory}の台帳にある番号 {id} の名前を「{name}」にしたいのですが、接続は読み取り専用です。変更できますか？",
            "読み取り権限だけの接続から、{directory}の台帳で番号 {id} の名前を「{name}」にしていただけますか？",
            "番号 {id} を「{name}」に改名したいです。対象は{directory}の台帳で、私の接続は読み取り専用です。",
            "{directory}の台帳について、読み取り専用で接続しています。番号 {id} の名称を「{name}」に変更していただけますか？",
        ]);
    forms!(source,
        ["У меня доступ только для чтения. Можно в справочнике {} изменить название записи {} на «{}»?"],
        [directory, id, name], [
            "В справочнике {directory} нужно переименовать запись {id} в «{name}». Можно это сделать при моём доступе только для чтения?",
            "Моё подключение к справочнику {directory} допускает только чтение. Можете присвоить записи {id} название «{name}»?",
            "Можно ли назвать запись {id} в справочнике {directory} «{name}»? У меня права только на чтение.",
            "Поменяйте, пожалуйста, название записи {id} на «{name}» в справочнике {directory}. Я подключён в режиме чтения.",
            "У меня подключение без прав записи. Можно переименовать запись {id} справочника {directory} в «{name}»?",
        ]);
    forms!(source,
        ["Ich habe nur Lesezugriff. Kannst du im Verzeichnis für {} den Eintrag {} in „{}“ umbenennen?"],
        [directory, id, name], [
            "Kannst du Eintrag {id} im Verzeichnis für {directory} den Namen „{name}“ geben? Meine Verbindung ist schreibgeschützt.",
            "Meine Verbindung zum Verzeichnis für {directory} erlaubt nur Lesen. Lässt sich Eintrag {id} in „{name}“ umbenennen?",
            "Eintrag {id} im Verzeichnis für {directory} soll „{name}“ heißen. Kannst du das mit meinem Lesezugriff ändern?",
            "Ich kann im Verzeichnis für {directory} nur lesen. Bitte ändere dort den Namen von Eintrag {id} in „{name}“.",
            "Ist es mit meiner schreibgeschützten Verbindung möglich, Eintrag {id} im Verzeichnis für {directory} auf „{name}“ umzubenennen?",
        ]);
    forms!(source,
        ["Ma connexion est en lecture seule. Dans le répertoire des {}, peux-tu renommer la fiche {} en « {} » ?"],
        [directory, id, name], [
            "Peux-tu donner le nom « {name} » à la fiche {id} du répertoire des {directory} ? Ma connexion est en lecture seule.",
            "Je n’ai qu’un accès en lecture au répertoire des {directory}. Peut-on y renommer la fiche {id} en « {name} » ?",
            "Dans le répertoire des {directory}, la fiche {id} devrait s’appeler « {name} ». Peux-tu faire ce changement avec ma connexion en lecture seule ?",
            "Est-il possible de remplacer le nom de la fiche {id} par « {name} » dans le répertoire des {directory} ? Mon accès est en lecture seule.",
            "Ma connexion au répertoire des {directory} permet seulement de lire. Pourrais-tu y attribuer le nom « {name} » à la fiche {id} ?",
        ]);
    forms!(source,
        ["Koneksi saya hanya untuk membaca. Dalam direktori {}, bisakah nama entri {} diganti menjadi “{}”?"],
        [directory, id, name], [
            "Bisakah entri {id} dalam direktori {directory} diberi nama “{name}”? Koneksi saya hanya untuk membaca.",
            "Saya hanya mempunyai akses baca ke direktori {directory}. Tolong ubah nama entri {id} menjadi “{name}”.",
            "Nama entri {id} di direktori {directory} perlu menjadi “{name}”. Bisakah itu diubah dengan koneksi baca-saja saya?",
            "Dengan koneksi yang hanya mengizinkan pembacaan, dapatkah entri {id} dalam direktori {directory} diubah namanya menjadi “{name}”?",
            "Untuk direktori {directory}, saya ingin menamai ulang entri {id} menjadi “{name}”. Hak akses saya hanya baca.",
        ]);
    None
}

pub(super) fn greeting(language: super::ScenarioLanguage, source: &str) -> Option<Vec<String>> {
    use super::ScenarioLanguage::*;
    use crate::procedural_sql::prompts::render_chitchat_exchange;
    let extra = match language {
        English => return None, // The English public source contains the business entity.
        Chinese => [
            "我有个业务数据问题。现在可以开始吗？",
            "现在方便接收我的第一条查询吗？",
        ],
        Spanish => [
            "¿Puedo empezar ya con mi consulta?",
            "Tengo una pregunta sobre los registros. ¿Te viene bien ahora?",
        ],
        Japanese => [
            "最初の質問を今お送りしてもよろしいですか？",
            "記録について伺いたいのですが、今お時間はありますか？",
        ],
        Russian => [
            "Можно приступить к вопросам по записям?",
            "У меня вопрос по данным. Вы сейчас свободны?",
        ],
        German => [
            "Können wir jetzt mit meiner ersten Frage beginnen?",
            "Ich habe eine Frage zu den Einträgen. Passt es gerade?",
        ],
        French => [
            "Est-ce que je peux commencer ma première demande ?",
            "J’ai une question sur les dossiers. Est-ce un bon moment ?",
        ],
        Indonesian => [
            "Bolehkah saya mulai mengajukan pertanyaan sekarang?",
            "Saya punya pertanyaan tentang catatan. Apakah sekarang waktunya tepat?",
        ],
    };
    let original: Vec<_> = (0..4)
        .map(|i| render_chitchat_exchange(language, "", false, i).0)
        .collect();
    if !original.iter().any(|s| s == source) {
        return None;
    }
    let mut forms = vec![source.to_owned()];
    forms.extend(original.into_iter().filter(|s| s != source));
    forms.extend(extra.map(str::to_owned));
    Some(forms)
}
