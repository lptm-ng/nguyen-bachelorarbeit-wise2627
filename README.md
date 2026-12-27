# Bachelorarbeit WiSe26/27

Hochschule für Technik und Wirtschaft Berlin

Fachbereich 4: Informatik, Kommunikation und Wirtschaft

### Thema
**Von Bild zu IUPAC: Vision Transformer zur Generierung systematischer Bezeichnungen aus chemischen Strukturformeln**

### Zusammenfassung
Das folgende GitHub-Repo enthält die Code-Base der Bachelorarbeit. Der Verlauf von Datenbeschaffung bis zur Evaluation ist wie folgt:

![Verlaufsdiagramm](verlauf.png)

### Hinweise
Das Modell selbst ist nicht auf diesem Repo verfügbar, da dieses die Grenze der Speicherkapazitäten eines GitHub-Repos sprengt. Aus diesem Grund sind die Strukturformeln der Moleküle ebenfalls nicht vorhanden. Lokal, nach dem Trainieren (`trainer.py`), wird das Modell mit allen Parametern in `/iupac_vit` gespeichert. Evaluationsergebnisse sind in `/eval_results` hinterlegt. Beispielmoleküle sind in `/example_images`.
