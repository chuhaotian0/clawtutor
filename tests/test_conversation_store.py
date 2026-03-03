from clawtutor.conversation_store import ConversationStore, ReportStore


def test_conversation_store_create_save_and_get(tmp_path):
    store = ConversationStore(tmp_path)
    conv = store.create("c1", "evaluation", participants=["m1"])
    conv.add("user", "hello", model="m1")
    store.save(conv)

    loaded = store.get("c1")
    assert loaded is not None
    assert loaded.messages[0].content == "hello"


def test_conversation_store_list_conversations(tmp_path):
    store = ConversationStore(tmp_path)
    conv = store.create("c2", "discussion")
    store.save(conv)
    items = store.list_conversations(phase="discussion")
    assert any(i["id"] == "c2" for i in items)


def test_report_store_save_load_list(tmp_path):
    store = ReportStore(tmp_path)
    store.save_report("r1", {"score": 1})
    assert store.load_report("r1")["score"] == 1
    assert "r1" in store.list_reports()
